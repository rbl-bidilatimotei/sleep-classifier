# Recovery evidence in the offline acceptance report

The optional recovery configuration adds the reviewed notebook-60 result to the static acceptance page.
It uses the same saved replay, lifecycle, and idle-expiry evidence as the earlier page.
The report adds a dedicated recovery section with the audited CPU bundle and source revision.
Each earlier configuration preserves its original report format and output destination.

The recovery section shows the healthy control and one accepted-reply loss. The control recorded 76 requests
for 76 accepted events. The fault case recorded 77 requests for 76 accepted events, one exact receipt, and
zero duplicate records.

## Evidence binding

The operator report and its sibling `verification.json` come from the tracked December 16 archive.
The builder matches the review's report digest and verifies the counters, saved package identity, and
server-reported state against the baseline. It recomputes the audit input digest and the ordered-record
digest using the verified historical replay. It substitutes only the recovery bundle ID for that comparison.

The output keeps the recovery runtime separate from the earlier runtime used by the baseline evidence.
The archived wheel hash comes from the operator's offline package review. Building the page needs the
original acceptance inputs and the two archived recovery JSON files.

## Build the page

Choose a fresh output directory in the recovery config if the default report already exists.

```bash
uv run --locked --no-sync --group service --extra cpu python \
  -m sleep_classifier.service_acceptance_report \
  --config configs/service-acceptance-report-recovery.yaml --run
```

Open `artifacts/service-acceptance-report-recovery/run-01/index.html`.
The corresponding JSON uses schema 1.2.0 and adds `response_loss_recovery`.
The output records hashes for both archived recovery sources.
The page summarizes the saved controlled loss experiment. The saved model state and package metadata
remain reported evidence.
