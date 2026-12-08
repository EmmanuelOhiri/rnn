"""Two experiments for a CNN explainer, on CIFAR-10 and a single GPU.

Part A, shift test. Trains five networks on CIFAR-10 with the same split, seed and
optimizer as mlp_vs_cnn_cifar10.py, then moves every test image 0 to 8 pixels
(horizontally, and diagonally) and records two things at each shift:
  - test accuracy
  - consistency: the share of test images whose predicted class is unchanged
    from the unshifted image
Networks:
  1. MLP                 the feedforward baseline
  2. CNN                 three conv blocks, flatten, two dense layers (as before)
  3. CNN + augmentation  the same, trained on randomly flipped and shifted images
  4. CNN-GAP             three conv blocks, global average pooling, one dense layer
  5. CNN-GAP + augmentation

Part B, speed test. Training and inference throughput (images per second) for
the same small CNN on 32 x 32 images and for ResNet-18 on 224 x 224 images, each
in four settings: 32-bit or 16-bit mixed precision, and the default NCHW memory
layout or channels-last (NHWC). Part B uses random images; only speed is measured.

Part C, parameter comparison. Counts the weights in one 3 x 3 convolution and in
a dense layer that maps the same input to an output of the same size. No GPU needed.

Needs: torch, torchvision (torchvision downloads CIFAR-10, about 170 MB).
Run:   python cnn_shift_and_speed.py
       python cnn_shift_and_speed.py --skip-speed     (part A and C only)
       python cnn_shift_and_speed.py --dry-run        (random data, quick check)
"""
import argparse
import csv
import json
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, models

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="./data")
parser.add_argument("--epochs", type=int, default=15)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-shift", type=int, default=8)
parser.add_argument("--skip-speed", action="store_true")
parser.add_argument("--dry-run", action="store_true", help="random images, no download")
args, _ = parser.parse_known_args()  # also works when pasted into a notebook cell

device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()
gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

# ================================================================ part C
def n_params(m):
    return sum(p.numel() for p in m.parameters())

conv = nn.Conv2d(3, 32, 3, padding=1)                  # 3 x 32 x 32 in, 32 x 32 x 32 out
dense_in, dense_out = 3 * 32 * 32, 32 * 32 * 32
dense_params = dense_in * dense_out + dense_out          # weights + biases, not allocated
param_report = {"conv_3x3_3to32": n_params(conv), "dense_same_shape": dense_params,
                "ratio": round(dense_params / n_params(conv))}
print(f"Part C: one 3x3 conv layer (3 -> 32 channels, 32x32 image): {n_params(conv):,} parameters")
print(f"        dense layer with the same input and output sizes:   {dense_params:,} parameters "
      f"({param_report['ratio']:,}x more)\n", flush=True)

# ================================================================ part A: data
if args.dry_run:
    g = torch.Generator().manual_seed(args.seed)
    train_x = torch.rand(2000, 3, 32, 32, generator=g)
    train_y = torch.randint(0, 10, (2000,), generator=g)
    test_x = torch.rand(500, 3, 32, 32, generator=g)
    test_y = torch.randint(0, 10, (500,), generator=g)
    args.epochs = 2
else:
    train_set = datasets.CIFAR10(args.data, train=True, download=True)
    test_set = datasets.CIFAR10(args.data, train=False, download=True)
    to_tensor = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255
    train_x, train_y = to_tensor(train_set), torch.tensor(train_set.targets)
    test_x, test_y = to_tensor(test_set), torch.tensor(test_set.targets)

# Normalize with training statistics only. After this, 0 is the average color,
# so zero padding fills vacated pixels with the average color.
mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
std = train_x.std(dim=(0, 2, 3), keepdim=True)
train_x, test_x = (train_x - mean) / std, (test_x - mean) / std

rng = torch.Generator().manual_seed(args.seed)
order = torch.randperm(len(train_x), generator=rng)
n_val = len(train_x) // 10
val_idx, fit_idx = order[:n_val], order[n_val:]
splits = {
    "train": (train_x[fit_idx].to(device), train_y[fit_idx].to(device)),
    "val": (train_x[val_idx].to(device), train_y[val_idx].to(device)),
    "test": (test_x.to(device), test_y.to(device)),
}
print(f"device: {gpu}  train: {len(fit_idx)}  validation: {n_val}  test: {len(test_x)}")

def shift(x, dx, dy):
    """Move images dx pixels right and dy pixels down; vacated pixels become 0 (average color)."""
    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    out[..., dy:, dx:] = x[..., :h - dy, :w - dx]
    return out

def augment(x):
    """Random horizontal flip and a random shift of up to 4 pixels each way (pad, then crop)."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    padded = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (b,), device=x.device)
    ox = torch.randint(0, 9, (b,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (oy[:, None] + ar)[:, None, :, None]
    cols = (ox[:, None] + ar)[:, None, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ci = torch.arange(3, device=x.device)[None, :, None, None]
    return padded[bi, ci, rows, cols]

# ================================================================ part A: models
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )
    def forward(self, x):
        return self.layers(x)

def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))

class CNN(nn.Module):
    """Same network as mlp_vs_cnn_cifar10.py: conv blocks, flatten, two dense layers."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128),  # 32 -> 16 -> 8 -> 4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, 10),
        )
    def forward(self, x):
        return self.layers(x)

class CNNGAP(nn.Module):
    """Same conv blocks, then global average pooling: each of the 128 channels is
    averaged over the whole 4 x 4 map, so the classifier no longer sees where a
    feature appeared, only how strongly."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 10),
        )
    def forward(self, x):
        return self.layers(x)

# ================================================================ part A: training
@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)])

history, results, curves = [], [], []

def run(name, make_model, augmented):
    torch.manual_seed(args.seed)
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    x, y = splits["train"]
    vx, vy = splits["val"]
    best_val, best_state, best_epoch = -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for idx in torch.randperm(len(x), device=device).split(args.batch_size):
            xb = augment(x[idx]) if augmented else x[idx]
            loss = F.cross_entropy(model(xb), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        val = 100 * (predict(model, vx) == vy).float().mean().item()
        history.append({"run": name, "epoch": epoch, "train_loss": round(total_loss / len(x), 4),
                        "val_acc": round(val, 2)})
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  {name:<24} epoch {epoch:>2}  train loss {total_loss / len(x):.3f}  val {val:.1f}%",
              flush=True)
    model.load_state_dict(best_state)
    train_seconds = time.time() - t0

    # Shift test on the 10,000 test images
    tx, ty = splits["test"]
    base = predict(model, tx)
    for direction in ("horizontal", "diagonal"):
        for s in range(args.max_shift + 1):
            dx, dy = (s, 0) if direction == "horizontal" else (s, s)
            p = predict(model, shift(tx, dx, dy))
            curves.append({"run": name, "direction": direction, "shift_px": s,
                           "test_acc": round(100 * (p == ty).float().mean().item(), 2),
                           "consistency": round(100 * (p == base).float().mean().item(), 2)})
    # Share of test images whose prediction changes for at least one horizontal shift of 1-4 px
    changed = torch.zeros_like(base, dtype=torch.bool)
    for s in range(1, 5):
        changed |= predict(model, shift(tx, s, 0)) != base
    test_acc = 100 * (base == ty).float().mean().item()
    results.append({"run": name, "params": n_params(model), "best_epoch": best_epoch,
                    "val_acc": round(best_val, 2), "test_acc": round(test_acc, 2),
                    "changed_by_1_to_4px_pct": round(100 * changed.float().mean().item(), 2),
                    "train_seconds": round(train_seconds, 1)})
    print(f"{name}: test {test_acc:.1f}%, prediction changes under a 1-4 px shift for "
          f"{100 * changed.float().mean().item():.1f}% of test images, {train_seconds:.0f} s",
          flush=True)

run("MLP", MLP, augmented=False)
run("CNN", CNN, augmented=False)
run("CNN + augmentation", CNN, augmented=True)
run("CNN-GAP", CNNGAP, augmented=False)
run("CNN-GAP + augmentation", CNNGAP, augmented=True)

print(f"\nPart A: test accuracy by horizontal shift (pixels)")
print(f"{'run':<26}" + "".join(f"{s:>7}" for s in range(args.max_shift + 1)))
for r in results:
    row = [c["test_acc"] for c in curves if c["run"] == r["run"] and c["direction"] == "horizontal"]
    print(f"{r['run']:<26}" + "".join(f"{v:>7.1f}" for v in row))
print(f"\nPart A: consistency with the unshifted prediction, horizontal shift (pixels)")
for r in results:
    row = [c["consistency"] for c in curves if c["run"] == r["run"] and c["direction"] == "horizontal"]
    print(f"{r['run']:<26}" + "".join(f"{v:>7.1f}" for v in row))

with open("results_shift.json", "w") as f:
    json.dump({"results": results, "parameters": param_report, "epochs": args.epochs,
               "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
               "device": gpu, "torch": torch.__version__, "dry_run": args.dry_run}, f, indent=2)
with open("shift_curves.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "direction", "shift_px", "test_acc", "consistency"])
    w.writeheader()
    w.writerows(curves)
with open("history_shift.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "epoch", "train_loss", "val_acc"])
    w.writeheader()
    w.writerows(history)
print("saved results_shift.json, shift_curves.csv and history_shift.csv", flush=True)

# ================================================================ part B: speed
if args.skip_speed or device != "cuda":
    if device != "cuda":
        print("\nPart B skipped: no GPU.")
    raise SystemExit

del splits, train_x, test_x
torch.cuda.empty_cache()
torch.backends.cudnn.benchmark = True    # let cuDNN pick the fastest algorithm per shape

def throughput(make_model, image_size, batch, half, channels_last, train, steps=50, repeats=3):
    torch.manual_seed(0)
    model = make_model().to(device)
    x = torch.randn(batch, 3, image_size, image_size, device=device)
    y = torch.randint(0, 10 if image_size == 32 else 1000, (batch,), device=device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    model.train(train)

    def step():
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            if train:
                loss = F.cross_entropy(model(x), y)
            else:
                with torch.no_grad():
                    model(x)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    for _ in range(15):                      # warm-up, includes cuDNN algorithm search
        step()
    torch.cuda.synchronize()
    rates = []
    for _ in range(repeats):
        t0 = time.time()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        rates.append(steps * batch / (time.time() - t0))
    return round(statistics.median(rates))

speed = []
configs = [("FP32, NCHW", False, False), ("FP32, channels-last", False, True),
           ("FP16 mixed, NCHW", True, False), ("FP16 mixed, channels-last", True, True)]
benchmarks = [("Small CNN, 32x32", CNN, 32, 512),
              ("ResNet-18, 224x224", lambda: models.resnet18(weights=None), 224, 64)]
print(f"\nPart B: images per second on {gpu} (random data)")
for bench_name, make, size, batch in benchmarks:
    for cfg_name, half, cl in configs:
        row = {"model": bench_name, "setting": cfg_name, "batch": batch}
        for mode in ("train", "inference"):
            row[mode] = throughput(make, size, batch, half, cl, train=(mode == "train"))
        speed.append(row)
        print(f"  {bench_name:<20} {cfg_name:<27} train {row['train']:>8,}   "
              f"inference {row['inference']:>8,}", flush=True)

with open("results_speed.json", "w") as f:
    json.dump({"results": speed, "device": gpu, "torch": torch.__version__,
               "cudnn": torch.backends.cudnn.version()}, f, indent=2)
print(f"\nsaved results_speed.json\n{gpu}, torch {torch.__version__}, "
      f"{time.time() - start:.0f} s total")
