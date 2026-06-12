import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_DIR = Path("findings/csv")
OUT_DIR = Path("figures")

FORECASTERS = ["tcn", "lstm", "transformer", "xgboost"]
SOURCES = ["tcn", "lstm", "transformer", "ensemble"]
LABELS = {"tcn": "TCN", "lstm": "LSTM", "transformer": "Transformer", "xgboost": "XGBoost", "ensemble": "Ensemble"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})


def load_results():
    results = pd.read_csv(CSV_DIR / "rv_001_fixed_ratio_results.csv")
    repeats = pd.read_csv(CSV_DIR / "rv_001_fixed_ratio_random_repeats.csv")
    summary = pd.read_csv(CSV_DIR / "rv_001_fixed_ratio_random_repeats_summary.csv")
    return results, repeats, summary


def heatmap_figure(results: pd.DataFrame) -> None:
    util = results[results["method"] == "utility_selected"].set_index(["model", "source"])["mse"]
    real = results[results["method"] == "real_only"].set_index("model")["mse"]

    mse = np.zeros((len(SOURCES), len(FORECASTERS)))
    rel = np.zeros_like(mse)
    for j, model in enumerate(FORECASTERS):
        for i, source in enumerate(SOURCES):
            mse[i, j] = util.loc[(model, source)]
            rel[i, j] = 100.0 * (mse[i, j] - real.loc[model]) / real.loc[model]

    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    vmax = np.abs(rel).max()
    im = ax.imshow(rel, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    for j, model in enumerate(FORECASTERS):
        best_i = int(np.argmin(mse[:, j]))
        for i in range(len(SOURCES)):
            weight = "bold" if i == best_i else "normal"
            ax.text(j, i, f"{mse[i, j]:.4f}", ha="center", va="center", fontsize=8, fontweight=weight)
        ax.add_patch(plt.Rectangle((j - 0.5, best_i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.8))

    ax.set_xticks(range(len(FORECASTERS)))
    ax.set_xticklabels([f"{LABELS[m]}\n(real-only {real.loc[m]:.4f})" for m in FORECASTERS], fontsize=7.5)
    ax.set_yticks(range(len(SOURCES)))
    ax.set_yticklabels([LABELS[s] for s in SOURCES])
    ax.set_xlabel("Downstream forecaster")
    ax.set_ylabel("Synthetic source (generator)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Test MSE vs real-only (%)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def policy_vs_random_figure(results: pd.DataFrame, repeats: pd.DataFrame) -> None:
    util = results[results["method"] == "utility_selected"].set_index(["model", "source"])["mse"]
    real = results[results["method"] == "real_only"].set_index("model")["mse"]

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.7), sharex=False)
    rng = np.random.default_rng(0)
    for ax, model in zip(axes, FORECASTERS):
        for i, source in enumerate(SOURCES):
            draws = repeats[(repeats["model"] == model) & (repeats["source"] == source)]["mse"].to_numpy()
            x = np.full(len(draws), i) + rng.uniform(-0.12, 0.12, size=len(draws))
            ax.scatter(x, draws, s=10, color="0.65", zorder=1, label="random draws" if (model == FORECASTERS[0] and i == 0) else None)
            ax.scatter([i], [draws.mean()], s=46, marker="_", color="0.2", linewidths=2, zorder=2,
                       label="random mean" if (model == FORECASTERS[0] and i == 0) else None)
            ax.scatter([i], [util.loc[(model, source)]], s=34, marker="D", color="#c44e52", zorder=3,
                       label="utility-selected" if (model == FORECASTERS[0] and i == 0) else None)
        ax.axhline(real.loc[model], color="#4c72b0", linewidth=1.1, linestyle="--",
                   label="real-only" if model == FORECASTERS[0] else None)
        ax.set_xticks(range(len(SOURCES)))
        ax.set_xticklabels([LABELS[s] for s in SOURCES], rotation=30, ha="right")
        ax.set_title(f"{LABELS[model]} forecaster")
        ax.margins(x=0.12)
    axes[0].set_ylabel("Test MSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_policy_vs_random.pdf", bbox_inches="tight")
    plt.close(fig)


def ex_ante_table() -> None:
    df = pd.read_csv(CSV_DIR / "derived_ex_ante_selection.csv")
    lines = []
    for _, row in df.iterrows():
        util_by_gen = json.loads(row["val_utility_by_generator"].replace('""', '"'))
        best_gen = max(util_by_gen, key=util_by_gen.get)
        assert best_gen == row["ex_ante_generator"]
        beats_real = "yes" if row["beats_real_only"] else "no"
        beats_rand = "yes" if row["beats_best_random_mean_any_gen"] else "no"
        lines.append(
            f"{LABELS[row['forecaster']]} & {LABELS[row['ex_ante_generator']]} & "
            f"{row['ex_ante_val_utility']:.4f} & {row['ex_ante_test_mse']:.4f} & "
            f"{row['real_only_test_mse']:.4f} & {beats_real} & {beats_rand} & "
            f"{int(row['rank_among_9_setups'])}/9 & {row['regret_vs_test_best']:.4f} \\\\"
        )
    (OUT_DIR / "tab_ex_ante_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, repeats, summary = load_results()
    heatmap_figure(results)
    policy_vs_random_figure(results, repeats)
    ex_ante_table()
    print("wrote", sorted(p.name for p in OUT_DIR.iterdir()))


if __name__ == "__main__":
    main()
