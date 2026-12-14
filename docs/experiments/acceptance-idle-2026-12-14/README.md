# Offline acceptance report with idle evidence

Date: 2026-12-14

The saved-evidence preflight passed. It combines 76 replay events, 11 lifecycle cases, and six idle-expiry cases.
The decisive idle response precedes its conservative cutoff by 0.496277708 seconds.
The original acceptance JSON and HTML remain byte-identical. All selected source files remain unchanged.

The new report uses acceptance schema 1.1. The original configuration still produces schema 1.0.
`report.json` archives the combined result. `verification.json` records the independent offline checks and output hashes.
The standalone HTML remains local at `artifacts/acceptance-idle-preflight-2026-12-14/run-01/index.html`.

Validation passed 915 explicitly selected synthetic tests and Ruff checks.
Notebooks 53 and 56 executed from fresh kernels with operation cells disabled.
HTML tests checked deterministic output, escaping, accessible SVG structure, and notebook export gates.
Visual browser inspection was unavailable. No visual inspection result is claimed.

The preflight forbade HTTP client creation, model loading, and runtime verification.
It used no live requests, training, GPU, or final-test observations.
Hashes bind local evidence bytes; they do not supply signatures or remote attestation.
The idle configuration hash identifies declared settings, not independently observed server settings.
