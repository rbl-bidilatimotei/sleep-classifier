# Deep and REM classification errors in development

Light was the most frequent wrong prediction for both Deep and REM in the frozen fixed-lag
motion recipe. It accounted for 1,419 of 1,592 Deep errors and 2,126 of 2,280 REM errors.
The audit uses 22,708 saved held-out epochs from the same five development folds as the
[participant sensitivity audit](../development-participant-sensitivity/README.md).

| True stage | Target epochs | Recall, pooled | Recall, equal participant | Predicted Light, pooled | Predicted Light, equal participant | Light share of errors, pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Deep | 3,119 | 48.96% | 42.17% | 45.50% | 50.22% | 89.13% |
| REM | 4,860 | 53.09% | 53.53% | 43.74% | 42.82% | 93.25% |

The equal-participant view averages each person's prediction proportions for the true stage.
Each stage has targets for 25 of the 26 participants. Participants without targets for that
stage are excluded from its average. The pooled view weights each epoch equally.
The Light share of errors uses incorrect predictions as its denominator and therefore differs
from the predicted-Light columns, which use all targets of the given stage.

Giving each person equal weight increases Deep-to-Light confusion by 4.72 percentage points.
The Deep-to-Light result therefore persists when longer Deep recordings have less influence.
The REM results change by less than one percentage point between the two views.
These are descriptive results for the observed development cohort.

Run from the repository root with the archived development predictions available.

```bash
PYTHONPATH="$PWD/src" python3 -S -m sleep_classifier.development_sensitivity \
  --study artifacts/fixed-lag-motion-mps-grouped-validation --stage-errors
```

The [JSON report](report.json) records every prediction destination, the supports, and the same
verified source hashes as the omission audit. The analysis uses saved predictions and keeps the
final test reserved.
