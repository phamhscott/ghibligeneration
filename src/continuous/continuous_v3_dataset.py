"""Continuous task v3 — Step 1: build a cached corpus of DAC latents @ 44.1 kHz.

Upgrade from v2 (EnCodec 24 kHz, 128-dim latent) to DAC 44.1 kHz. We store
the post-projection / pre-quantization "latents" tensor — shape (72, 516)
for a 6 s clip at 44.1 kHz (9 codebooks × 8 dims/codebook, 86 Hz frame
rate). Decoding is via DAC's `quantizer.from_latents` → `decoder`.

Why this space (72-dim) and not the raw encoder output (1024-dim)?
The quantizer projection reduces dimensionality by ~14× while the
inverse path (`from_latents → out_proj → decoder`) is bit-identical to
the full path on real codes (RMSE ~5e-6). This makes diffusion modeling
tractable without sacrificing decode quality.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))

import dac

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
MAESTRO_DIR = ROOT / "data" / "maestro-v3.0.0"
MAESTRO_CSV = MAESTRO_DIR / "maestro-v3.0.0.csv"
MANIFEST = ROOT / "out" / "v5_calm_corpus" / "_manifest.csv"
OUT_DIR = ROOT / "out" / "cont_v3_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SR = 44_100               # DAC 44.1 kHz model (native MAESTRO rate)
CLIP_SEC = 6.0
CLIP_SAMPLES = int(CLIP_SEC * SR)        # 264 600
LATENT_DIM = 72                          # 9 codebooks × 8 dims (DAC 44 kHz config)
LATENT_FRAMES = CLIP_SAMPLES // 512      # 516 (DAC hop = 512)

MAX_CLIPS_TRAIN = 6_000
MAX_CLIPS_VAL = 500
MAX_CLIPS_TEST = 500
BATCH_ENCODE = 8                          # smaller — 44.1k audio is heavier


def load_dac():
    model_path = dac.utils.download(model_type="44khz")
    m = dac.DAC.load(model_path)
    return m.to(DEVICE).eval()


@torch.no_grad()
def encode_batch(model, batch):
    """batch: (B, samples) float32 in [-1, 1] → (B, 72, T) DAC latents."""
    x = batch.unsqueeze(1).to(DEVICE)            # (B, 1, samples)
    z_e = model.encoder(x)                        # (B, 1024, T) continuous
    _, _, latents, _, _ = model.quantizer(z_e)    # (B, 72, T)
    return latents.cpu()


def main():
    csv = pd.read_csv(MAESTRO_CSV)
    csv["midi_stem"] = csv["midi_filename"].apply(lambda p: Path(p).stem)
    stem_to_audio = dict(zip(csv["midi_stem"], csv["audio_filename"]))

    manifest = pd.read_csv(MANIFEST)
    manifest["audio_path"] = manifest["piece"].map(
        lambda s: MAESTRO_DIR / stem_to_audio[s] if s in stem_to_audio else None)
    manifest = manifest.dropna(subset=["audio_path"]).reset_index(drop=True)
    print(f"loaded {len(manifest)} calm windows")

    print("loading DAC 44.1 kHz...")
    model = load_dac()

    rng = np.random.default_rng(2025)
    raw_per_split = {"train": [], "validation": [], "test": []}
    N_CLIPS_PER_WIN = 2

    for audio_path, group in tqdm(manifest.groupby("audio_path"),
                                  desc="extracting clips"):
        audio_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        audio = torch.from_numpy(audio_np[:, 0])
        if sr != SR:
            audio = torchaudio.functional.resample(
                audio.unsqueeze(0), sr, SR).squeeze(0)

        for _, row in group.iterrows():
            t0, t1 = float(row["t0"]), float(row["t1"])
            s0, s1 = int(t0 * SR), int(t1 * SR)
            seg = audio[s0:s1]
            if len(seg) < CLIP_SAMPLES * N_CLIPS_PER_WIN * 0.9:
                continue
            usable = max(len(seg) - CLIP_SAMPLES, 1)
            starts = np.linspace(0, usable, N_CLIPS_PER_WIN + 1)[:-1].astype(int)
            jitter = rng.integers(-SR // 8, SR // 8 + 1, size=N_CLIPS_PER_WIN)
            for st, jt in zip(starts, jitter):
                s = max(0, min(int(st) + int(jt), usable))
                clip = seg[s:s + CLIP_SAMPLES]
                if len(clip) < CLIP_SAMPLES:
                    continue
                peak = clip.abs().max().item()
                if peak < 1e-3:
                    continue
                clip = clip * (0.95 / max(peak, 1e-6))
                raw_per_split[row["split"]].append(clip)

    caps = {"train": MAX_CLIPS_TRAIN,
            "validation": MAX_CLIPS_VAL,
            "test": MAX_CLIPS_TEST}

    print()
    splits_latents = {}
    splits_audio_i16 = {}
    for split_name, clips in raw_per_split.items():
        if len(clips) > caps[split_name]:
            idx = rng.permutation(len(clips))[:caps[split_name]]
            clips = [clips[i] for i in idx]
        if not clips:
            continue
        audio_i16 = torch.stack([(c * 32767.0).clamp(-32768, 32767).short()
                                  for c in clips])
        zs = []
        for i in tqdm(range(0, len(clips), BATCH_ENCODE),
                      desc=f"  encoding {split_name}"):
            chunk = torch.stack(clips[i:i + BATCH_ENCODE])
            z = encode_batch(model, chunk)
            zs.append(z)
        latents = torch.cat(zs, dim=0).to(torch.float16)
        splits_latents[split_name] = latents
        splits_audio_i16[split_name] = audio_i16
        print(f"  {split_name:>10s}: latents={tuple(latents.shape)}  "
              f"audio={tuple(audio_i16.shape)}")

    # Per-channel normalization stats from train set
    if "train" in splits_latents:
        train_lat = splits_latents["train"].float()
        mean = train_lat.mean(dim=(0, 2))        # (72,)
        std  = train_lat.std(dim=(0, 2)).clamp(min=1e-5)
        print(f"  latent stats: mean range=[{mean.min():.3f},{mean.max():.3f}]  "
              f"std range=[{std.min():.3f},{std.max():.3f}]")
    else:
        mean = torch.zeros(LATENT_DIM); std = torch.ones(LATENT_DIM)

    for split_name in splits_latents:
        torch.save({
            "latents_f16": splits_latents[split_name],
            "audio_i16":   splits_audio_i16[split_name],
            "sr":          SR,
            "clip_sec":    CLIP_SEC,
            "latent_dim":  LATENT_DIM,
            "latent_frames": LATENT_FRAMES,
            "mean":        mean,
            "std":         std,
        }, OUT_DIR / f"{split_name}.pt")
        print(f"  wrote {OUT_DIR / f'{split_name}.pt'}")


if __name__ == "__main__":
    main()
