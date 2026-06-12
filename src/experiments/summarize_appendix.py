from pathlib import Path

import pandas as pd

MILESTONES = Path("results/milestones/full")
OUT_DIR = Path("figures")

FORECASTERS = ["tcn", "lstm", "transformer", "xgboost"]
LABELS = {"tcn": "TCN", "lstm": "LSTM", "transformer": "Transformer", "xgboost": "XGBoost", "ensemble": "Ensemble"}

RETURN_RUNS = {
    "tcn": "full_011_tcn_filter",
    "lstm": "full_012_lstm_filter",
    "transformer": "full_013_transformer_filter",
    "ensemble": "full_014_ensemble_filter",
}


def load_return_run(run: str) -> pd.DataFrame:
    main = pd.read_csv(MILESTONES / f"{run}_final_results.csv")
    tf_path = MILESTONES / f"{run}_transformer_forecaster_results.csv"
    if tf_path.exists():
        main = pd.concat([main, pd.read_csv(tf_path)], ignore_index=True)
    return main


def return_path_table() -> None:
    lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Source & Forecaster & Real MSE & Corr. & Best util.\ MSE & Ratio & $\Delta$ \\",
        r"\midrule",
    ]
    print("\n=== return-path runs (full_011-014) ===")
    for source, run in RETURN_RUNS.items():
        df = load_return_run(run)
        for model in FORECASTERS:
            sub = df[df["model"] == model]
            if sub.empty:
                continue
            real_rows = sub[sub["method"] == "real_only"]
            real = real_rows["mse"].iloc[0]
            corr = real_rows["pred_true_corr"].iloc[0]
            util = sub[sub["method"] == "utility_selected"]
            best = util.loc[util["mse"].idxmin()]
            delta = 100 * (best["mse"] - real) / real
            lines.append(
                f"{LABELS[source]} & {LABELS[model]} & {real:.4f} & ${corr:.3f}$ & "
                f"{best['mse']:.4f} & {best['ratio']:.3g} & ${delta:+.2f}\\%$ \\\\"
            )
            print(f"src {source:12s} fc {model:12s} real {real:.4f} corr {corr:+.3f} "
                  f"best-util {best['mse']:.4f} @ r={best['ratio']:.3g} ({delta:+.2f}%)")
        if source != list(RETURN_RUNS)[-1]:
            lines.append("\\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_DIR / "tab_returnpath_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return_path_table()


if __name__ == "__main__":
    main()
