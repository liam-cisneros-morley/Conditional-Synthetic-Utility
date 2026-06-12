

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BATCH_SCORES = ROOT / "results/milestones/full/rv_001_fixed_ratio_batch_scores.json"
RESULTS = ROOT / "findings/csv/rv_001_fixed_ratio_results.csv"
REPEATS_SUMMARY = ROOT / "findings/csv/rv_001_fixed_ratio_random_repeats_summary.csv"
OUT = ROOT / "findings/csv/derived_ex_ante_selection.csv"

FORECASTERS = ["tcn", "lstm", "transformer", "xgboost"]
GENERATORS = ["tcn", "lstm", "transformer", "ensemble"]


def main() -> None:
    with open(BATCH_SCORES) as f:
        batch_scores = json.load(f)

    results = pd.read_csv(RESULTS)
    repeats = pd.read_csv(REPEATS_SUMMARY)

    rows = []
    for forecaster in FORECASTERS:
        best_utils = {}
        for gen in GENERATORS:
            pair = batch_scores[gen][forecaster]
            best = max(pair["scores"], key=lambda s: s["utility"])
            best_utils[gen] = best["utility"]

        ex_ante_gen = max(best_utils, key=best_utils.get)

        pick = results[
            (results["model"] == forecaster)
            & (results["source"] == ex_ante_gen)
            & (results["method"] == "utility_selected")
        ]
        assert len(pick) == 1, (forecaster, ex_ante_gen, len(pick))
        pick_mse = float(pick["mse"].iloc[0])

        # rank among all 9 setups for this forecaster (8 synthetic rows + real_only)
        fc_rows = results[results["model"] == forecaster]
        real_mse = float(
            fc_rows[fc_rows["method"] == "real_only"]["mse"].iloc[0]
        )
        synth_rows = fc_rows[fc_rows["method"] != "real_only"]
        all_mses = synth_rows["mse"].tolist() + [real_mse]
        rank = sorted(all_mses).index(pick_mse) + 1

        best_row = fc_rows.loc[fc_rows["mse"].idxmin()]

        rep = repeats[
            (repeats["model"] == forecaster) & (repeats["source"] == ex_ante_gen)
        ]
        assert len(rep) == 1
        random_mean_mse = float(rep["random_mean_mse"].iloc[0])
        random_min_mse = float(rep["random_min_mse"].iloc[0])

        rep_fc = repeats[repeats["model"] == forecaster]
        best_random_mean = float(rep_fc["random_mean_mse"].min())

        rows.append(
            {
                "forecaster": forecaster,
                "ex_ante_generator": ex_ante_gen,
                "ex_ante_val_utility": best_utils[ex_ante_gen],
                "val_utility_by_generator": json.dumps(
                    {g: round(u, 6) for g, u in best_utils.items()}
                ),
                "ex_ante_test_mse": pick_mse,
                "real_only_test_mse": real_mse,
                "beats_real_only": pick_mse < real_mse,
                "random_mean_mse_same_gen": random_mean_mse,
                "beats_random_mean_same_gen": pick_mse < random_mean_mse,
                "random_min_mse_same_gen": random_min_mse,
                "best_random_mean_any_gen": best_random_mean,
                "beats_best_random_mean_any_gen": pick_mse < best_random_mean,
                "rank_among_9_setups": rank,
                "test_best_setup": f"{best_row['source']}/{best_row['method']}",
                "test_best_mse": float(best_row["mse"]),
                "ex_ante_is_test_best": pick_mse == float(best_row["mse"]),
                "regret_vs_test_best": pick_mse - float(best_row["mse"]),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)

    pd.set_option("display.width", 200)
    print(out.drop(columns=["val_utility_by_generator"]).to_string(index=False))
    print()
    for r in rows:
        print(f"{r['forecaster']}: val utilities by generator = {r['val_utility_by_generator']}")
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
