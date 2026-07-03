"""Latent stitching: generate a longer coherent v3 piece by anchoring each
new 6 s clip's first frames to the previous clip's tail frames.

The UNet is unconditional, but we can fake "continue from this audio" via
flow-matching inpainting (RePaint trick):

  At every sampling step, re-impose the correct noised value on the
  anchor region:    x_anchor(t)  =  (1-t)*data_anchor  +  t*noise_anchor

  The unanchored region denoises freely.  The UNet's receptive field
  ties the free region to the anchored one, so the new clip's start
  matches the previous clip's tail and the rest extends from there.

Start clip: re-derive clip 8 from the variety run (seed=101, batch idx 8)
since the user picked that one.  After it, stitch N_STITCHED-1 more
clips chained off each other.  Crossfade the overlap region in audio
to hide any DAC edge mismatch at the seams.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))

from continuous_v2_model import UNet1DFlowNet, FlowModelWrapper
import dac
import continuous_v3_polish as v3_polish

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
DATA_DIR = ROOT / "out" / "cont_v3_data"
CKPT = ROOT / "out" / "cont_v3_ckpt" / "unet1d.pt"
OUT_DIR = ROOT / "out" / "cont_v3_stitched"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR = 44_100
LATENT_DIM = 72
LATENT_FRAMES = 516
STEPS = 80
GUIDANCE = 1.3

# Stitching params
ANCHOR_FRAMES = 80          # ~80 / 86 fps ≈ 0.93 s anchor window
N_STITCHED = 5              # total clips chained together
START_SEED = 101            # variety seed
START_IDX = 8               # user picked this clip


# ── Sampler (standard, no anchor) ────────────────────────────────────────────

@torch.no_grad()
def sample_batch(model, n, seed):
    torch.manual_seed(seed)
    x = torch.randn(n, LATENT_DIM, LATENT_FRAMES, device=DEVICE)
    ts = torch.linspace(1.0, 0.0, STEPS + 1, device=DEVICE)
    for i in range(STEPS):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = (t_cur - t_next).item()
        v1 = model(x, t_cur.expand(n)) * GUIDANCE
        x_pred = x - dt * v1
        if t_next.item() > 0:
            v2 = model(x_pred, t_next.expand(n)) * GUIDANCE
            x = x - 0.5 * dt * (v1 + v2)
        else:
            x = x_pred
    return x


# ── Anchored sampler (inpainting on the first ANCHOR_FRAMES frames) ──────────

@torch.no_grad()
def sample_anchored(model, anchor_data_norm, anchor_noise, init_seed):
    """Generate one (1, 72, 516) latent whose first ANCHOR_FRAMES frames are
    fixed to anchor_data_norm (already normalized).  anchor_noise is the
    fixed Gaussian endpoint used at t=1 for the anchor trajectory.
    """
    torch.manual_seed(init_seed)
    x = torch.randn(1, LATENT_DIM, LATENT_FRAMES, device=DEVICE)
    # At t=1 the anchor region is pure noise (specifically anchor_noise)
    x[0, :, :ANCHOR_FRAMES] = anchor_noise

    ts = torch.linspace(1.0, 0.0, STEPS + 1, device=DEVICE)
    for i in range(STEPS):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = (t_cur - t_next).item()
        t_n = t_next.item()

        v1 = model(x, t_cur.expand(1)) * GUIDANCE
        x_pred = x - dt * v1
        # Re-impose anchor trajectory at the next time
        if t_n > 0:
            x_pred[0, :, :ANCHOR_FRAMES] = (
                (1.0 - t_n) * anchor_data_norm + t_n * anchor_noise
            )
        else:
            x_pred[0, :, :ANCHOR_FRAMES] = anchor_data_norm

        if t_n > 0:
            v2 = model(x_pred, t_next.expand(1)) * GUIDANCE
            x = x - 0.5 * dt * (v1 + v2)
            x[0, :, :ANCHOR_FRAMES] = (
                (1.0 - t_n) * anchor_data_norm + t_n * anchor_noise
            )
        else:
            x = x_pred
            x[0, :, :ANCHOR_FRAMES] = anchor_data_norm
    return x   # (1, 72, 516), normalized


# ── Decode and concat ────────────────────────────────────────────────────────

@torch.no_grad()
def decode_one(dac_model, latents_norm, mean, std):
    z = latents_norm * std[None, :, None] + mean[None, :, None]
    z_q, _, _ = dac_model.quantizer.from_latents(z.to(DEVICE))
    return dac_model.decoder(z_q).squeeze(1).cpu()[0]


def peak_normalize(a, peak=0.85):
    m = a.abs().max().item()
    return a if m < 1e-6 else a * (peak / m)


def crossfade_concat(clips, overlap_samples):
    """Each later clip's first `overlap_samples` overlaps the previous clip's
    last `overlap_samples` via equal-power crossfade."""
    out = clips[0].clone()
    for c in clips[1:]:
        n_xf = min(overlap_samples, len(out) // 2, len(c) // 2)
        # Equal-power crossfade
        t = torch.linspace(0, 1, n_xf)
        fade_in = torch.sin(t * (np.pi / 2))
        fade_out = torch.cos(t * (np.pi / 2))
        tail = out[-n_xf:] * fade_out
        head = c[:n_xf] * fade_in
        out = torch.cat([out[:-n_xf], tail + head, c[n_xf:]])
    return out


def main():
    payload = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    inner = UNet1DFlowNet(**payload["config"]).to(DEVICE)
    inner.load_state_dict(payload["ema_state"])
    inner.eval()
    model = FlowModelWrapper(inner)

    meta = torch.load(DATA_DIR / "train.pt", weights_only=False)
    mean = meta["mean"].to(DEVICE)
    std = meta["std"].to(DEVICE)

    print("loading DAC 44.1 kHz...")
    dac_model = dac.DAC.load(dac.utils.download(model_type="44khz")).to(DEVICE).eval()

    # Step 1: re-derive the start clip (clip 8 from variety run)
    print(f"re-deriving start clip (seed={START_SEED}, idx={START_IDX})...")
    start_batch = sample_batch(model, n=10, seed=START_SEED)
    clips_norm = [start_batch[START_IDX]]    # (72, 516)
    print(f"  start clip norm-stats: mean={clips_norm[0].mean():.3f} "
          f"std={clips_norm[0].std():.3f}")

    # Step 2: stitch additional clips
    print(f"\nstitching {N_STITCHED - 1} more clips ({ANCHOR_FRAMES}-frame anchor)...")
    for k in range(1, N_STITCHED):
        prev = clips_norm[-1]
        anchor_data = prev[:, -ANCHOR_FRAMES:].clone()        # (72, 80)
        torch.manual_seed(2000 + k)
        anchor_noise = torch.randn(LATENT_DIM, ANCHOR_FRAMES, device=DEVICE)
        x_next = sample_anchored(
            model,
            anchor_data_norm=anchor_data,
            anchor_noise=anchor_noise,
            init_seed=3000 + k,
        )
        clips_norm.append(x_next[0])
        # Quick diff check: does the anchor in the new clip match the previous tail?
        diff = (x_next[0, :, :ANCHOR_FRAMES] - anchor_data).abs().max().item()
        print(f"  clip {k}: anchor max-abs-diff={diff:.2e}   "
              f"new-region std={x_next[0, :, ANCHOR_FRAMES:].std():.3f}")

    # Step 3: decode each clip
    print("\ndecoding...")
    audio_clips = []
    for c in clips_norm:
        wav = decode_one(dac_model, c.unsqueeze(0), mean, std)
        wav = peak_normalize(wav, 0.85)
        audio_clips.append(wav)

    # Step 4: concat with overlap = ANCHOR_FRAMES * DAC hop (512)
    overlap_samples = ANCHOR_FRAMES * 512
    final = crossfade_concat(audio_clips, overlap_samples)
    final = peak_normalize(final, 0.9)
    final_np = final.numpy().astype(np.float32)
    print(f"\nfinal length: {len(final_np) / SR:.2f} s "
          f"({N_STITCHED} clips x 6 s, {overlap_samples/SR:.2f} s overlap each)")

    raw_path = OUT_DIR / "stitched_raw.wav"
    sf.write(str(raw_path), final_np, SR)
    print(f"  raw:    {raw_path}")

    # Polish (gentle)
    polished = v3_polish.polish(final_np, SR, "gentle")
    polish_wav = OUT_DIR / "stitched_polish_gentle.wav"
    sf.write(str(polish_wav), polished, SR)
    polish_mp3 = ROOT / "continuous_unconditioned_v3_stitched.mp3"
    sf.write(str(polish_mp3), polished, SR, format="MP3")
    print(f"  polish: {polish_wav}")
    print(f"  -> {polish_mp3}")


if __name__ == "__main__":
    main()
