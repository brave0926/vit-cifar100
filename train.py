import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from data import get_loaders
from resnet import ResNetCIFAR
from vit import ViT


def set_seed(seed):
    # same random starting point every time → reproducible runs
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(args):
    """Model + optimizer + lr schedule. Each model uses its own standard recipe."""
    if args.model == "resnet56":
        # Stage 1 recipe (He et al.): SGD, lr 0.1, divided by 10 at 50% and 75% of training
        model = ResNetCIFAR(depth=56, residual=True, num_classes=100)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        milestones = [round(args.epochs * 0.5), round(args.epochs * 0.75)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
    else:
        # ViT recipe (Dosovitskiy et al.): AdamW, linear warmup, then cosine decay
        model = ViT(num_classes=100)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
        warmup = args.warmup

        def lr_factor(epoch):                        # epoch counts from 0
            if epoch < warmup:
                return (epoch + 1) / warmup          # 0.2, 0.4, ... 1.0
            progress = (epoch - warmup) / max(1, args.epochs - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))   # 1.0 -> 0.0

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    return model, optimizer, scheduler


def evaluate(model, loader, device, use_amp):
    # forward only: no backward, no update
    model.eval()
    total_loss, wrong, n = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                scores = model(images)
                loss = F.cross_entropy(scores, labels, reduction="sum")
            total_loss += loss.item()
            wrong += (scores.argmax(dim=1) != labels).sum().item()
            n += labels.size(0)
    return total_loss / n, 100.0 * wrong / n          # avg loss, error %


def main():
    # ---------- settings from the command line ----------
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet56", "vit"], required=True)
    parser.add_argument("--epochs", type=int, default=164)       # same budget for both models
    parser.add_argument("--batch-size", type=int, default=128)   # same budget for both models
    parser.add_argument("--warmup", type=int, default=5, help="ViT only: warmup epochs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"                          # mixed precision only on GPU
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)

    # ---------- data, model, optimizer ----------
    train_loader, test_loader = get_loaders(args.batch_size, args.workers)
    model, optimizer, scheduler = build(args)
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())

    # save the settings next to the results
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"device": device, "params": params,
                                "optimizer": type(optimizer).__name__}, f, indent=2)
    print(f"{args.model} | params {params:,} | device {device} | AMP {use_amp} | "
          f"optimizer {type(optimizer).__name__}")

    # ---------- training ----------
    log_path = os.path.join(out_dir, "log.csv")
    start = time.time()
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "train_err", "test_loss", "test_err", "time_s"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            total_loss, wrong, n = 0.0, 0, 0

            for images, labels in train_loader:            # one loop = one circle
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    scores = model(images)                         # 1. forward
                    loss = F.cross_entropy(scores, labels)         # 2. loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()                                    # 3. backward
                optimizer.step()                                   # 4. update

                total_loss += loss.item() * labels.size(0)
                wrong += (scores.argmax(dim=1) != labels).sum().item()
                n += labels.size(0)

            scheduler.step()                                       # lr schedule, once per epoch
            train_loss, train_err = total_loss / n, 100.0 * wrong / n
            test_loss, test_err = evaluate(model, test_loader, device, use_amp)
            dt = time.time() - t0

            writer.writerow([epoch, f"{lr:.6f}", f"{train_loss:.4f}", f"{train_err:.2f}",
                             f"{test_loss:.4f}", f"{test_err:.2f}", f"{dt:.1f}"])
            f.flush()                                              # write to disk now
            print(f"epoch {epoch:3d}/{args.epochs} | lr {lr:.5f} | "
                  f"train loss {train_loss:.3f} err {train_err:5.2f}% | "
                  f"test loss {test_loss:.3f} err {test_err:5.2f}% | {dt:.0f}s")

    total_min = (time.time() - start) / 60
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print(f"Done in {total_min:.1f} min. Final test error: {test_err:.2f}%  -> results in {out_dir}/")


if __name__ == "__main__":
    main()
