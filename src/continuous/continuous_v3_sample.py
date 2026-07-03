"""Continuous task v3 — Step 4: sample DAC latents from the trained UNet,
decode via DAC's quantizer.from_latents → decoder, and write the final mp3.

Same Heun sampler + EMA + velocity-guidance + candidate-filter pipeline as
v2, but the latent space is DAC's 72-dim per-codebook projection at 86 Hz
frame rate (44.1 kHz audio output).
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from continuous_v2_model import (
    UNet1DFlowNet, FlowModelWrapper, count_params,
)

import dac

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
DATA_DIR = ROOT / "out" / "cont_v3_data"
CKPT_DIR = ROOT / "out" / "cont_v3_ckpt"
OUT_DIR = ROOT / "out" / "cont_v3_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_MP3 = ROOT / "continuous_unconditioned.mp3"
FINAL_WAV = ROOT / "continuous_unconditioned.wav"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SR = 44_100
LATENT_DIM = 72
LATENT_FRAMES = 516
CLIP_SAMPLES = LATENT_FRAMES * 512

N_STEPS = 80
N_CANDIDATES = 64       # smaller than v2 — DAC clips are larger
N_FINAL = 5
CROSSFADE_SEC = 0.4
SEED_BASE = 7
VELOCITY_GUIDANCE = 1.3


# ── Heun (2nd-order) ODE sampler ─────────────────────────────────────────────

@torch.no_grad()
def sample_heun(model, n, mean, std, steps=N_STEPS, guidance=VELOCITY_GUIDANCE,
                device=DEVICE):
    x = torch.randn(n, LATENT_DIM, LATENT_FRAMES, device=device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = (t_cur - t_next).item()
        v1 = model(x, t_cur.expand(n)) * guidance
        x_pred = x - dt * v1
        if t_next.item() > 0:
            v2 = model(x_pred, t_next.expand(n)) * guidance
            x = x - 0.5 * dt * (v1 + v2)
        else:
            x = x_pred
    z = x * std.to(device)[None, :, None] + mean.to(device)[None, :, None]
    return z


# ── DAC helpers ──────────────────────────────────────────────────────────────

def load_dac():
    m = dac.DAC.load(dac.utils.download(model_type="44khz"))
    return m.to(DEVICE).eval()


@torch.no_grad()
def decode_latents(dac_model, latents):
    """latents: (B, 72, T) un-normalized DAC pre-quant projection → audio."""
    latents = latents.to(DEVICE)
    # Quantize through DAC's per-codebook codebooks to snap to in-distribution
    z_q, z_p, codes = dac_model.quantizer.from_latents(latents)
    wav = dac_model.decoder(z_q)
    return wav.squeeze(1).cpu()


# ── Score + concat ───────────────────────────────────────────────────────────

def quality_score(audio):
    a = audio.abs()
    rms = audio.pow(2).mean().sqrt().item()
    pk = a.max().item()
    if pk < 0.005 or rms < 0.005:
        return -1e9
    pk_rms = pk / max(rms, 1e-6)

    # Windowed envelope (longer window at 44.1 kHz)
    win = 2048
    a_np = audio.numpy() if isinstance(audio, torch.Tensor) else audio
    env = np.array([np.sqrt((a_np[i:i + win] ** 2).mean())
                    for i in range(0, len(a_np) - win, win // 2)])
    env_dyn = float(env.std() / (env.mean() + 1e-9))

    if env_dyn < 0.4 or env_dyn > 1.2:
        env_score = -10
    else:
        env_score = 10 - abs(env_dyn - 0.7) * 20
    ratio_score = -abs(np.log(pk_rms + 1e-6) - np.log(6.0)) * 5
    rms_score = min(rms, 0.15) * 100
    return env_score + ratio_score + rms_score


def crossfade_concat(clips, sr=SR, fade_sec=CROSSFADE_SEC):
    fade_n = int(fade_sec * sr)
    out = clips[0].clone()
    for c in clips[1:]:
        fade_n_eff = min(fade_n, len(out) // 2, len(c) // 2)
        fade_in = torch.linspace(0, 1, fade_n_eff)
        fade_out = 1 - fade_in
        tail = out[-fade_n_eff:] * fade_out
        head = c[:fade_n_eff] * fade_in
        out = torch.cat([out[:-fade_n_eff], tail + head, c[fade_n_eff:]])
    return out


def peak_normalize(a, peak=0.9):
    m = a.abs().max().item()
    if m < 1e-6:
        return a
    return a * (peak / m)


# ── Driver ───────────────────────────────────────────────────────────────────

def main():
    ckpt_path = CKPT_DIR / "unet1d.pt"
    if not ckpt_path.exists():
        raise SystemExit("missing v3 unet1d.pt — train first")

    print(f"loading {ckpt_path.name}...")
    payload = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = payload["config"]
    inner = UNet1DFlowNet(**cfg).to(DEVICE)
    inner.load_state_dict(payload["ema_state"])
    inner.eval()
    model = FlowModelWrapper(inner)
    print(f"  params: {count_params(inner)/1e6:.2f}M  best_val={payload['best_val']:.4f}")

    print("loading normalization stats...")
    train_meta = torch.load(DATA_DIR / "train.pt", weights_only=False)
    mean, std = train_meta["mean"], train_meta["std"]

    print("loading DAC 44.1 kHz...")
    dac_model = load_dac()

    # Sanity round-trip
    print("sanity: round-trip on a held-out test clip...")
    test_d = torch.load(DATA_DIR / "test.pt", weights_only=False)
    real_audio = test_d["audio_i16"][:1].float() / 32767.0       # (1, samples)
    with torch.no_grad():
        z_e = dac_model.encoder(real_audio.unsqueeze(1).to(DEVICE))
        z_q, _, lat, _, _ = dac_model.quantizer(z_e)
        wav_rt = dac_model.decoder(z_q).squeeze(1).cpu()
    sf.write(str(OUT_DIR / "roundtrip_real.wav"),
             real_audio[0].numpy(), SR)
    sf.write(str(OUT_DIR / "roundtrip_recon.wav"),
             wav_rt[0].numpy(), SR)
    m = min(wav_rt.shape[1], real_audio.shape[1])
    diff = (wav_rt[0, :m] - real_audio[0, :m]).pow(2).mean().sqrt().item()
    print(f"  round-trip RMSE: {diff:.4f}")

    torch.manual_seed(SEED_BASE)
    print(f"\nsampling {N_CANDIDATES} candidates (Heun, {N_STEPS} steps, "
          f"guidance={VELOCITY_GUIDANCE})...")
    z = sample_heun(model, N_CANDIDATES, mean, std, steps=N_STEPS)
    print(f"  latent stats: mean={z.mean().item():.3f}  std={z.std().item():.3f}")

    print("decoding through DAC...")
    audios = []
    for i in range(0, N_CANDIDATES, 4):
        chunk = z[i:i + 4]
        audios.append(decode_latents(dac_model, chunk))
    audios = torch.cat(audios, dim=0)
    print(f"  audio shape: {tuple(audios.shape)}")

    audios = torch.stack([peak_normalize(a, 0.85) for a in audios])
    scores = np.array([quality_score(a) for a in audios])
    order = np.argsort(-scores)
    print(f"  top-5 scores: {scores[order[:5]]}")

    for k in range(min(8, len(order))):
        sf.write(str(OUT_DIR / f"v3_{k:02d}.wav"),
                 audios[order[k]].numpy(), SR)

    final = crossfade_concat([audios[i] for i in order[:N_FINAL]])
    final = peak_normalize(final, 0.9)
    final_np = final.numpy().astype(np.float32)
    print(f"\nfinal length: {len(final_np) / SR:.1f} s")

    try:
        sf.write(str(FINAL_MP3), final_np, SR, format="MP3")
        final_path = FINAL_MP3
    except Exception as e:
        print(f"  mp3 failed ({e}) — writing wav")
        sf.write(str(FINAL_WAV), final_np, SR)
        final_path = FINAL_WAV

    out_summary = {
        "codec": "DAC 44.1 kHz",
        "n_steps": N_STEPS,
        "n_candidates": N_CANDIDATES,
        "n_final": N_FINAL,
        "velocity_guidance": VELOCITY_GUIDANCE,
        "final_path": str(final_path),
        "final_seconds": len(final_np) / SR,
        "roundtrip_rmse": diff,
        "top_scores": scores[order[:N_FINAL]].tolist(),
    }
    with open(OUT_DIR / "sample_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"wrote {final_path}")


if __name__ == "__main__":
    main()
