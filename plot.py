import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")                 # save to file, no window needed
import matplotlib.pyplot as plt

# run folder -> (label, color)
RUNS = [
    ("resnet56", "ResNet-56", "tab:red"),
    ("vit",      "ViT",       "tab:blue"),
]


def read_log(path):
    epochs, train_err, test_err, times = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_err.append(float(row["train_err"]))
            test_err.append(float(row["test_err"]))
            times.append(float(row["time_s"]))
    return epochs, train_err, test_err, times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs", help="folder with resnet56/ and vit/")
    args = parser.parse_args()

    fig, (ax_train, ax_test) = plt.subplots(1, 2, figsize=(12, 4.5))
    rows = []
    for folder, label, color in RUNS:
        path = os.path.join(args.runs, folder, "log.csv")
        if not os.path.exists(path):
            print(f"skip {label}: {path} not found")
            continue
        epochs, train_err, test_err, times = read_log(path)
        if not epochs:
            print(f"skip {label}: {path} is empty")
            continue
        with open(os.path.join(args.runs, folder, "config.json")) as f:
            cfg = json.load(f)
        ax_train.plot(epochs, train_err, color=color, label=label)
        ax_test.plot(epochs, test_err, color=color, label=label)
        rows.append((label, cfg["params"], cfg["optimizer"], epochs[-1],
                     train_err[-1], test_err[-1], sum(times) / 60))     # FINAL epoch

    if not rows:
        print(f"No log.csv found in {args.runs}/")
        return

    for ax, title in ((ax_train, "Training error"), (ax_test, "Test error")):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("error (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle("CIFAR-100, same budget: ResNet-56 (CNN) vs ViT (Transformer)")
    plt.tight_layout()
    png_path = os.path.join(args.runs, "curves.png")
    plt.savefig(png_path, dpi=150)

    table = ["| Model | Params | Optimizer | Epochs | Final train err (%) | Final test err (%) | Test acc (%) | Time (min) |",
             "|-------|--------|-----------|--------|---------------------|--------------------|--------------|------------|"]
    for label, params, opt, epoch, train_e, test_e, minutes in rows:
        table.append(f"| {label} | {params:,} | {opt} | {epoch} | {train_e:.2f} | "
                     f"{test_e:.2f} | {100 - test_e:.2f} | {minutes:.1f} |")
    text = "\n".join(table) + "\n"
    md_path = os.path.join(args.runs, "results.md")
    with open(md_path, "w") as f:
        f.write(text)

    print(text)
    print(f"Saved {png_path} and {md_path}")


if __name__ == "__main__":
    main()
