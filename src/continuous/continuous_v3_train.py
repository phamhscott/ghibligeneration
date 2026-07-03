"""Continuous task v3 — Step 2: train flow-matching UNet on DAC latents.

Same flow-matching objective as v2; only the latent space changes from
EnCodec 24 kHz (128, 450) to DAC 44.1 kHz (72, 516). We reuse the v2
UNet1D model code — it already accepts in_ch as a config parameter.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from continuous_v2_model import (
    UNet1DFlowNet, count_params, save_flow_model,
)

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
DATA_DIR = ROOT / "out" / "cont_v3_data"
CKPT_DIR = ROOT / "out" / "cont_v3_ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training hyperparams
BATCH = 16
EPOCHS = 120
LR = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
NUM_WORKERS = 2
LOG_EVERY = 100
EMA_DECAY = 0.9995

# Model config — same 56M architecture as v2 final, but in_ch=72 for DAC
MODEL_CFG = dict(
    in_ch=72,
    base=256,
    t_dim=256,
    blocks_per_level=3,
    mults=(1, 2, 3),
    mid_attn=True,
    attn_heads=8,
)


class LatentDataset(Dataset):
    def __init__(self, pt_path: Path):
        d = torch.load(pt_path, weights_only=False)
        self.latents = d["latents_f16"]
        self.mean = d["mean"]
        self.std = d["std"]

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        z = self.latents[idx].float()
        z = (z - self.mean[:, None]) / self.std[:, None]
        return z


def flow_step(model, x1, device):
    B = x1.shape[0]
    x1 = x1.to(device, non_blocking=True)
    x0 = torch.randn_like(x1)
    t = torch.rand(B, device=device)
    t_view = t.view(B, 1, 1)
    x_t = (1 - t_view) * x0 + t_view * x1
    target = x1 - x0
    pred = model(x_t, t)
    return F.mse_loss(pred, target)


def evaluate(model, loader):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x in loader:
            loss = flow_step(model, x, DEVICE)
            total += loss.item() * x.shape[0]
            n += x.shape[0]
    model.train()
    return total / max(n, 1)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def state_dict(self):
        return self.shadow


def main():
    print(f"device: {DEVICE}")
    train_ds = LatentDataset(DATA_DIR / "train.pt")
    val_ds = LatentDataset(DATA_DIR / "validation.pt")
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")
    print(f"latent shape: {tuple(train_ds[0].shape)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    torch.manual_seed(2025)
    model = UNet1DFlowNet(**MODEL_CFG).to(DEVICE)
    print(f"params: {count_params(model)/1e6:.2f}M")
    ema = EMA(model, decay=EMA_DECAY)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    history = {"train": [], "val": [], "val_ema": []}
    best_val = float("inf")
    best_path = CKPT_DIR / "unet1d.pt"
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for step, x in enumerate(train_loader):
            opt.zero_grad()
            loss = flow_step(model, x, DEVICE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            ema.update(model)
            tot += loss.item() * x.shape[0]
            n += x.shape[0]
            if (step + 1) % LOG_EVERY == 0:
                print(f"  ep{epoch:>2}  step{step+1:>4}  loss={tot/n:.4f}",
                      flush=True)
        train_loss = tot / max(n, 1)
        val_loss = evaluate(model, val_loader)

        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state_dict())
        val_ema = evaluate(model, val_loader)
        model.load_state_dict(backup)

        sched.step()
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        history["val_ema"].append(val_ema)
        elapsed = time.time() - t_start
        print(f"  ep{epoch:>2} done  train={train_loss:.4f}  val={val_loss:.4f}  "
              f"val_ema={val_ema:.4f}  lr={opt.param_groups[0]['lr']:.2e}  "
              f"elapsed={elapsed/60:.1f}min",
              flush=True)
        if val_ema < best_val:
            best_val = val_ema
            save_flow_model(model, best_path, config=MODEL_CFG,
                            ema_state=ema.state_dict(),
                            n_params=count_params(model),
                            history=history, best_val=best_val, epoch=epoch)
            print(f"    [saved new best @ ep{epoch}: val_ema={val_ema:.4f}]",
                  flush=True)

    summary = {
        "n_params": count_params(model),
        "best_val_ema": best_val,
        "ckpt": str(best_path),
        "history": history,
        "config": MODEL_CFG,
    }
    with open(CKPT_DIR / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nbest val_ema={best_val:.4f}  ckpt={best_path}")


if __name__ == "__main__":
    main()
