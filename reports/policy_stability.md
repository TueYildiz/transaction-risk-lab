# Why the review threshold did not carry forward

## Scope

This exploratory diagnostic uses only the existing policy development period.
The final held-out test is not loaded. The model is not retrained and the
saved review threshold, model artifacts and test report are
not changed.

The policy period is split into three chronological blocks of 19,685,
19,685 and 19,684 transactions. Transactions at the same timestamp stay
together. The first block is used to choose a separate diagnostic threshold
under the existing constraints (at most 1% reviewed, at most 50% observed
false discoveries); that threshold is then held fixed on the other two
blocks. These blocks are development data, not a new independent test.

## Results

| Policy block | Fixed early threshold: frauds / reviews (precision) | Model ranking, top 1% | Amount-only ranking, top 1% | Model ranking, top 0.1% |
|---|---:|---:|---:|---:|
| Early (threshold fit) | 36 / 72 (50.0%) | 60 / 196 (30.6%) | 3 / 196 (1.5%) | 15 / 19 (78.9%) |
| Middle (forward check) | 13 / 58 (22.4%) | 35 / 196 (17.9%) | 4 / 196 (2.0%) | 8 / 19 (42.1%) |
| Late (forward check) | 11 / 68 (16.2%) | 33 / 196 (16.8%) | 4 / 196 (2.0%) | 4 / 19 (21.1%) |

At the same 1% budget, the model captured more frauds than the amount-only
baseline in all three development blocks. But neither the early threshold
nor the smaller 0.1% review budget sustained 50% precision in the forward
checks. The early threshold also captured only 13 of 700 and 11 of 591 frauds
in those checks. These are small reviewed samples; the drop does not, by
itself, identify its cause.

## Decision

Retain this as a ranking experiment, not as a decision rule that meets the
50% precision requirement. Do not select a replacement using the observed
final test. A next experiment should compare alternatives on multiple
chronological development windows with enough alerts to quantify
uncertainty, then verify a selected policy on a genuinely unseen period.
If a later dataset is unavailable, report the proposed policy as exploratory.

Run from the project root after preparing the local model bundle and Parquet
files:

```bash
python -m src.policy_diagnostic
```

The command prints the diagnostic as JSON without modifying files.
