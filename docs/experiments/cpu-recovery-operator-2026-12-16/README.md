# Notebook 60 operator recovery audit

Date: 2026-12-16

The [saved audit](report.json) passed against the revision `3e27466` CPU bundle and wheel.
The control accepted 76 events in 76 requests.
The fault run accepted the same 76 events in 77 requests.
The observer dropped the accepted reply at zero-based sequence 35, the motion watermark at 30 seconds.

The client made one exact retry and received the saved receipt bytes.
Both runs released the same ordered records, with two predicted epochs, one skipped epoch, and zero duplicate records.
The terminal state digest matches the earlier CPU replay.
The server reported unchanged weights, evaluation mode, and no gradients.

The [offline review](verification.json) matched the report to the local wheel, bundle, deployment copy, and checked-in synthetic inputs.
The ordered-record digest also matches the earlier CPU replay after adjusting only its bundle ID.
The native export record passed parity on all 4,587 development epochs against the saved reference.
The checkpoint file digest matches the earlier CPU export.

These results describe one controlled reply loss through the local service.
They provide no rate estimate for network failures or sleep-stage accuracy.
The HTTP response reports model integrity. The selected wheel hash records the local packaging input.

The review made no live requests and restored no model.
The original executed notebook is retained in `artifacts/recovery/cpu-recovery-operator-2026-12-16`.
The tracked notebook resets its flags and clears its outputs.
The reviewed evidence remains tied to `3e27466`. A later commit needs its own matching export and wheel for a fresh run.
