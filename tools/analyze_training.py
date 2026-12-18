"""Summarise and plot the YOLOv8 training log (training/results.csv).

    python tools/analyze_training.py            # prints the summary, writes training/plots/*.png

Outputs: final and best-epoch metrics, the epoch with the best mAP50-95 (what Ultralytics keeps as
best.pt), and loss / metric curves for the training and validation sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = {
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
    "metrics/mAP50(B)": "mAP@0.5",
    "metrics/mAP50-95(B)": "mAP@0.5:0.95",
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def summarise(df: pd.DataFrame) -> dict:
    fitness = 0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]  # how Ultralytics picks best.pt
    best = df.loc[fitness.idxmax()]
    last = df.iloc[-1]
    return {
        "epochs": int(last["epoch"]),
        "training_hours": round(float(last["time"]) / 3600, 2),
        "best_epoch": int(best["epoch"]),
        "best": {name: round(float(best[col]), 4) for col, name in METRICS.items()},
        "final": {name: round(float(last[col]), 4) for col, name in METRICS.items()},
    }


def plot(df: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, kind in zip(axes, ["box", "cls", "dfl"], strict=True):
        ax.plot(df["epoch"], df[f"train/{kind}_loss"], label="train")
        ax.plot(df["epoch"], df[f"val/{kind}_loss"], label="validation")
        ax.set(title=f"{kind} loss", xlabel="epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "losses.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col, name in METRICS.items():
        ax.plot(df["epoch"], df[col], label=name)
    ax.set(title="Validation metrics", xlabel="epoch", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=ROOT / "training" / "results.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "training" / "plots")
    args = parser.parse_args(argv)
    df = load(args.csv)
    summary = summarise(df)
    plot(df, args.out)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
