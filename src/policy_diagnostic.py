"""Chronological policy diagnostic. Reads development data only and writes nothing."""

import json

from src.baseline import evaluate_selection, select_amount_baseline
from src.final_evaluation import load_frozen_artifacts
from src.policy import apply_review_policy, load_policy_data, select_fdr_threshold

DEVELOPMENT_PERIODS = ("early", "middle", "late")
CAPACITY = 0.01


def split_policy_period(rows):
    """Return three chronological blocks without splitting equal timestamps."""
    if len(rows) < 3 or rows["TransactionDT"].isna().any():
        raise ValueError("Need at least three rows with timestamps.")
    ordered = rows.sort_values(["TransactionDT", "TransactionID"])
    first_cut = ordered["TransactionDT"].iloc[len(ordered) // 3]
    second_cut = ordered["TransactionDT"].iloc[2 * len(ordered) // 3]
    times = ordered["TransactionDT"]
    blocks = (
        ordered.loc[times.le(first_cut)],
        ordered.loc[times.gt(first_cut) & times.le(second_cut)],
        ordered.loc[times.gt(second_cut)],
    )
    if any(block.empty for block in blocks):
        raise ValueError("Timestamps do not permit three non-empty blocks.")
    return dict(zip(DEVELOPMENT_PERIODS, blocks))


def _score(bundle, block):
    features = block[bundle["feature_columns"]].copy()
    numeric = bundle["numeric_features"]
    features[numeric] = features[numeric].astype("float64")
    return bundle["model"].predict_proba(features)[:, 1]


def _evaluate_model_rule(block, scores, threshold, capacity):
    selected = apply_review_policy(
        block[["TransactionID"]], scores, threshold, capacity
    ).merge(
        block[["TransactionID", "isFraud"]],
        on="TransactionID",
        validate="one_to_one",
    )
    return evaluate_selection(block, selected)


def run_diagnostic(rows, bundle):
    blocks = split_policy_period(rows)
    scores = {name: _score(bundle, block) for name, block in blocks.items()}
    try:
        threshold, fit = select_fdr_threshold(blocks["early"], scores["early"])
    except ValueError as exc:
        if str(exc) != "No non-empty threshold meets the policy constraints.":
            raise
        threshold, fit = None, None

    results = {}
    for name, block in blocks.items():
        amount_selected, _ = select_amount_baseline(block, CAPACITY)
        methods = {
            "amount_top_1pct": evaluate_selection(block, amount_selected),
            "model_top_1pct": _evaluate_model_rule(block, scores[name], 0.0, CAPACITY),
            "model_top_0_1pct": _evaluate_model_rule(block, scores[name], 0.0, 0.001),
        }
        if name != "early" and threshold is not None:
            methods["fixed_early_threshold"] = _evaluate_model_rule(
                block, scores[name], threshold, CAPACITY
            )
        results[name] = {
            "rows": len(block),
            "frauds": int(block["isFraud"].sum()),
            "methods": methods,
        }
    return {
        "scope": "policy development period only; held-out test excluded",
        "early_threshold": threshold,
        "early_threshold_fit": fit,
        "blocks": results,
    }


if __name__ == "__main__":
    frozen_bundle, _ = load_frozen_artifacts()
    print(json.dumps(run_diagnostic(load_policy_data(), frozen_bundle), indent=2, allow_nan=False))
