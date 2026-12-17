# Participant sensitivity of the frozen development recipe

The fixed-lag motion recipe scored 66.30% pooled accuracy and 59.04% macro-F1 over 22,708 saved
out-of-fold predictions from 26 development participants. The audit removes one participant's
predictions at a time and recalculates the pooled metrics using the remaining rows.

| Metric | All participants | Minimum after omission | Maximum after omission |
| --- | ---: | ---: | ---: |
| Accuracy | 66.30% | 65.87% | 66.96% |
| Macro-F1 | 59.04% | 58.55% | 59.81% |
| Wake recall | 43.59% | 42.56% | 46.13% |
| Light recall | 78.89% | 78.15% | 80.05% |
| Deep recall | 48.96% | 46.20% | 51.47% |
| REM recall | 53.09% | 51.78% | 54.24% |

Pooled accuracy and macro-F1 vary by about one percentage point across the omissions. Deep recall
shows the widest range, at 5.27 percentage points. The ranges describe sensitivity to the
contribution of one person in this development cohort. They do not measure performance on new
participants or provide confidence intervals. The five existing fold checkpoints contribute
predictions for their own held-out participants.

The [machine-readable result](report.json) records the source hashes, target support, and full
precision. The calculation uses the tracked [chronological audit](../chronological-inference-2026-11-23/README.md)
to pin the grouped manifest and all five prediction CSVs. It checks participant membership against
the [baseline split](../../../configs/splits/baseline.json) before it reads the CSVs.

Run from the repository root with the original development results in place.

```bash
PYTHONPATH="$PWD/src" python3 -S -m sleep_classifier.development_sensitivity \
  --study artifacts/fixed-lag-motion-mps-grouped-validation
```

The command reads saved development predictions and prints aggregate JSON. It uses standard Python.
The final test stays reserved for the separate final evaluation.
