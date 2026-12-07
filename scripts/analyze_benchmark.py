"""Step 3: summarize scores into tables, paired significance tests, and plots.

Usage:
    python scripts/analyze_benchmark.py --out outputs/benchmark
Writes summary.md and figures to the output folder.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["baseline", "enhanced", "enhanced_real"]
LABELS = {"baseline": "SD3.5 (baseline)", "enhanced": "SD3.5 + enhancer",
          "enhanced_real": "SD3.5 + enhancer + ReAL"}


def paired(df: pd.DataFrame, a: str, b: str, mask=None) -> str:
    wide = df.pivot(index="id", columns="pipeline", values="clip_score")
    if mask is not None:
        wide = wide[wide.index.isin(mask)]
    diff = wide[b] - wide[a]
    nonzero = diff[diff.abs() > 1e-9]
    p = wilcoxon(nonzero).pvalue if len(nonzero) >= 5 else float("nan")
    return (f"| {LABELS[b]} vs {LABELS[a]} | {len(wide)} | {diff.mean():+.3f} | "
            f"{(diff > 0).mean():.0%} | {p:.3g} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/benchmark")
    args = ap.parse_args()
    out = Path(args.out)
    df = pd.read_csv(out / "scores.csv")
    df["pipeline"] = pd.Categorical(df.pipeline, ORDER, ordered=True)
    base_latency = df[df.pipeline == "baseline"].latency_s.mean()
    changed_ids = set(df[df.enhancer_changed].id)

    s = df.groupby("pipeline", observed=True).agg(
        clip_mean=("clip_score", "mean"), clip_sd=("clip_score", "std"), nfe=("nfe", "mean"),
        latency=("latency_s", "mean"), lpips=("lpips_vs_euler", "mean"))
    lines = [f"# Benchmark summary ({df.id.nunique()} prompts)", "",
             (out / "config.txt").read_text().replace("\n", "  \n") if (out / "config.txt").exists() else "",
             "## Overall", "",
             "| Pipeline | CLIPScore (mean ± sd) | NFE | Latency (s) | Speedup | LPIPS vs Euler |",
             "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for name, r in s.iterrows():
        lp = "—" if pd.isna(r.lpips) else f"{r.lpips:.3f}"
        lines.append(f"| {LABELS[name]} | {r.clip_mean:.2f} ± {r.clip_sd:.2f} | {r.nfe:.1f} | "
                     f"{r.latency:.2f} | {base_latency / r.latency:.2f}× | {lp} |")

    lines += ["", "## Paired CLIPScore differences (Wilcoxon signed-rank)", "",
              "| Comparison | Prompts | Mean Δ | Share improved | p-value |",
              "| :--- | :--- | :--- | :--- | :--- |",
              paired(df, "baseline", "enhanced")]
    if len(changed_ids) < df.id.nunique():  # only informative when some prompts were left unchanged
        lines.append(paired(df, "baseline", "enhanced", changed_ids).replace(
            "| SD3.5 + enhancer vs", "| SD3.5 + enhancer (changed prompts only) vs"))
    lines += [paired(df, "enhanced", "enhanced_real"),
              paired(df, "baseline", "enhanced_real")]
    lines.append(f"\nThe enhancer changed {len(changed_ids)} of {df.id.nunique()} prompts.")

    lines += ["", "## CLIPScore by category", "",
              df.pivot_table(index="category", columns="pipeline", values="clip_score",
                             observed=True).rename(columns=LABELS).round(2).to_markdown(),
              "", "## CLIPScore by specificity", "",
              df.pivot_table(index="specificity", columns="pipeline", values="clip_score",
                             observed=True).rename(columns=LABELS).round(2).to_markdown()]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    data = [df[df.pipeline == p].clip_score for p in ORDER]
    axes[0].boxplot(data, tick_labels=["Baseline", "+Enhancer", "+Enh.+ReAL"])
    axes[0].set_title("CLIPScore vs. original prompt")
    axes[1].bar(["Baseline", "+Enhancer", "+Enh.+ReAL"], s.latency, color=["#888", "#5b8def", "#e8743b"])
    axes[1].set_title("Mean latency (s)")
    axes[2].bar(["Baseline", "+Enhancer", "+Enh.+ReAL"], s.nfe, color=["#888", "#5b8def", "#e8743b"])
    axes[2].set_title("Mean model evaluations (NFE)")
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    sys.stdout.reconfigure(encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
