"""
scripts/collect_results.py
──────────────────────────
Aggregates acceptance_summary.json files, produces CSV + plots.

Usage:
    python scripts/collect_results.py \
        --specbench-data ./data/spec_bench \
        --out-dir        ./analysis
"""

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import seaborn as sns

# ── Constants ─────────────────────────────────────────────────────────────────
DRAFT_ORDER  = ["0.6B", "1.7B", "4B", "8B", "14B"]
TARGET_ORDER = ["8B", "14B", "30B", "235B"]

TARGET_LABELS = {
    "8B":   "8B-dense",
    "14B":  "14B-dense",
    "30B":  "30B-A3B (MoE)",
    "235B": "235B-A22B (MoE, FP8)",
}
COLORS = ["#55A868", "#8172B3", "#4C72B0", "#DD8452"]

DRAFT_SIZE_MAP = {
    "0.6B": 0.6, "1.7B": 1.7, "4B": 4.0, "8B": 8.0, "14B": 14.0
}


# ── Parsing ───────────────────────────────────────────────────────────────────
def parse_model_id(model_id: str) -> dict:
    """
    Formats:
      qwen3-{TARGET}-baseline-temp{TEMP}
      qwen3-{TARGET}-sps-draft{DRAFT}-gamma{GAMMA}-temp{TEMP}
    """
    parts       = model_id.split("-")
    target_tag  = parts[1]
    is_baseline = "baseline" in model_id
    draft_tag, gamma = None, None
    for p in parts:
        if p.startswith("draft"): draft_tag = p.replace("draft", "")
        if p.startswith("gamma"): gamma     = int(p.replace("gamma", ""))
    temp = 0.0
    for p in parts:
        if p.startswith("temp"):
            try: temp = float(p.replace("temp", ""))
            except ValueError: pass
    return {
        "target_tag":   target_tag,
        "draft_tag":    draft_tag if not is_baseline else "baseline",
        "gamma":        gamma,
        "temperature":  temp,
        "is_baseline":  is_baseline,
        "draft_size_b": DRAFT_SIZE_MAP.get(draft_tag) if draft_tag else None,
    }


def load_summaries(specbench_data: str) -> pd.DataFrame:
    pattern = str(Path(specbench_data) / "*" / "acceptance_summary.json")
    files   = glob.glob(pattern)
    if not files:
        print(f"[WARN] No summaries found: {pattern}")
    rows = []
    for fpath in files:
        with open(fpath) as f:
            d = json.load(f)
        meta = parse_model_id(d["model_id"])
        rows.append({
            **meta,
            "model_id":           d["model_id"],
            "acceptance_rate":    d.get("global_acceptance_rate"),
            "mean_accepted_tau":  d.get("global_mean_accepted_tokens"),
            "tokens_per_sec":     d.get("global_tokens_per_sec"),
            "n_questions":        d.get("n_questions"),
            "num_spec_tokens":    d.get("num_spec_tokens"),
        })
    return pd.DataFrame(rows)


def add_speedup(df: pd.DataFrame) -> pd.DataFrame:
    baselines = (
        df[df["is_baseline"]]
        .set_index("target_tag")["tokens_per_sec"]
        .to_dict()
    )
    df = df.copy()
    df["baseline_tps"] = df["target_tag"].map(baselines)
    df["speedup"]      = df["tokens_per_sec"] / df["baseline_tps"]
    return df


# ── Plots ─────────────────────────────────────────────────────────────────────
def _save(fig, out_dir: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(str(out_dir / f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    print(f"[plot] {out_dir}/{name}.png")
    plt.close(fig)


def plot_acceptance_rate(df, out_dir):
    sps = df[~df["is_baseline"]].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (target_tag, grp) in enumerate(sps.groupby("target_tag")):
        grp = grp.sort_values("draft_size_b")
        ax.plot(grp["draft_size_b"], grp["acceptance_rate"],
                marker="o", label=TARGET_LABELS.get(target_tag, target_tag),
                color=COLORS[i % len(COLORS)], linewidth=2, markersize=8)
    ax.set_xlabel("Draft Model Size (B params)", fontsize=12)
    ax.set_ylabel("Token Acceptance Rate  α", fontsize=12)
    ax.set_title("Acceptance Rate vs Draft Model Size\n(Qwen3 series, Spec-Bench)", fontsize=13)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xscale("log")
    ax.set_xticks([0.6, 1.7, 4, 8, 14])
    ax.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B"])
    ax.legend(title="Target Model", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "acceptance_rate_vs_draft_size")


def plot_mean_accepted_tokens(df, out_dir):
    sps = df[~df["is_baseline"]].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (target_tag, grp) in enumerate(sps.groupby("target_tag")):
        grp = grp.sort_values("draft_size_b")
        ax.plot(grp["draft_size_b"], grp["mean_accepted_tau"],
                marker="s", label=TARGET_LABELS.get(target_tag, target_tag),
                color=COLORS[i % len(COLORS)], linewidth=2, markersize=8)
    ax.set_xlabel("Draft Model Size (B params)", fontsize=12)
    ax.set_ylabel("Mean Accepted Tokens per Step  τ", fontsize=12)
    ax.set_title("Mean Accepted Tokens (τ) vs Draft Model Size\n(Qwen3 series, Spec-Bench)", fontsize=13)
    ax.set_xscale("log")
    ax.set_xticks([0.6, 1.7, 4, 8, 14])
    ax.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B"])
    ax.legend(title="Target Model", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "mean_accepted_tokens_vs_draft_size")


def plot_speedup(df, out_dir):
    sps   = df[~df["is_baseline"]].copy()
    n_targets = len([t for t in TARGET_ORDER if t in sps["target_tag"].unique()])
    width = 0.8 / max(n_targets, 1)
    x     = np.arange(len(DRAFT_ORDER))
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, target_tag in enumerate(TARGET_ORDER):
        grp = sps[sps["target_tag"] == target_tag].sort_values("draft_size_b")
        if grp.empty: continue
        ax.bar(x + i * width, grp["speedup"].values, width,
               label=TARGET_LABELS.get(target_tag, target_tag),
               color=COLORS[i % len(COLORS)], alpha=0.85, edgecolor="white")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="Baseline (1×)")
    ax.set_xticks(x + width * (n_targets - 1) / 2)
    ax.set_xticklabels(DRAFT_ORDER)
    ax.set_xlabel("Draft Model Size", fontsize=12)
    ax.set_ylabel("Speedup over Baseline", fontsize=12)
    ax.set_title("Wall-Clock Speedup vs Draft Model Size\n(Qwen3 targets, Spec-Bench)", fontsize=13)
    ax.legend(title="Target", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, out_dir, "speedup_vs_draft_size")


def plot_heatmap(df, out_dir, metric="acceptance_rate"):
    sps   = df[~df["is_baseline"]].copy()
    pivot = sps.pivot(index="draft_tag", columns="target_tag", values=metric)
    pivot = pivot.reindex(index=DRAFT_ORDER, columns=TARGET_ORDER)
    col_labels = [TARGET_LABELS.get(t, t) for t in TARGET_ORDER]
    fmt        = ".3f" if metric == "acceptance_rate" else ".2f"
    cbar_label = "Acceptance Rate α" if metric == "acceptance_rate" else "Mean Accepted Tokens τ"

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=fmt, cmap="YlGn",
                ax=ax, linewidths=0.5, cbar_kws={"label": cbar_label})
    ax.set_xticklabels(col_labels, rotation=15, ha="right")
    ax.set_xlabel("Target Model", fontsize=12)
    ax.set_ylabel("Draft Model", fontsize=12)
    ax.set_title(f"{cbar_label}\nDraft × Target  (Qwen3, Spec-Bench)", fontsize=12)
    _save(fig, out_dir, f"heatmap_{metric}")


def plot_gamma_sweep(df, out_dir):
    """Line plot: α vs γ for a fixed draft/target pair (if gamma sweep data exists)."""
    sps = df[~df["is_baseline"] & df["gamma"].notna()].copy()
    if sps.empty or sps["gamma"].nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, ((draft_tag, target_tag), grp) in enumerate(sps.groupby(["draft_tag", "target_tag"])):
        grp = grp.sort_values("gamma")
        label = f"draft={draft_tag} → {TARGET_LABELS.get(target_tag, target_tag)}"
        ax.plot(grp["gamma"], grp["acceptance_rate"],
                marker="o", label=label, linewidth=2, markersize=7)
    ax.set_xlabel("γ (speculative tokens per step)", fontsize=12)
    ax.set_ylabel("Token Acceptance Rate  α", fontsize=12)
    ax.set_title("Acceptance Rate vs γ\n(Qwen3, Spec-Bench)", fontsize=13)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0, decimals=0))
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    _save(fig, out_dir, "acceptance_rate_vs_gamma")


# ── CSV ───────────────────────────────────────────────────────────────────────
def export_csv(df, out_dir):
    cols = ["target_tag", "draft_tag", "gamma", "is_baseline",
            "acceptance_rate", "mean_accepted_tau",
            "speedup", "tokens_per_sec", "baseline_tps",
            "num_spec_tokens", "n_questions"]
    out  = df[[c for c in cols if c in df.columns]].copy()
    out  = out.sort_values(["target_tag", "draft_size_b"]
                           if "draft_size_b" in df.columns else ["target_tag"])
    path = out_dir / "results_summary.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"\n[csv] {path}")
    print(out.to_string(index=False))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specbench-data", default="./data/spec_bench")
    ap.add_argument("--out-dir",        default="./analysis")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_summaries(args.specbench_data)
    if df.empty:
        print("[ERROR] No results found. Run experiments first.")
        return

    df = add_speedup(df)

    plot_acceptance_rate(df, out_dir)
    plot_mean_accepted_tokens(df, out_dir)
    plot_speedup(df, out_dir)
    plot_heatmap(df, out_dir, "acceptance_rate")
    plot_heatmap(df, out_dir, "mean_accepted_tau")
    plot_gamma_sweep(df, out_dir)
    export_csv(df, out_dir)

    print("\n[done] Analysis complete.")


if __name__ == "__main__":
    main()
