# Offline HTTP evidence and notebook reuse verification

Execution and review date: 2026-12-09.
The [verification record](verification.json) describes offline checks of the operator's completed notebook-50 session.
Its expected manifest and response digests match the archived operator evidence.
The saved report and response bytes remained unchanged.

## Reproduction and correction

The previous notebook's actual submission cell reproduces `output_exists` against the completed output directory.
This happens before any HTTP request. The direct CLI correctly preserves immutable evidence.

The new actual submission cell returns `reuse` and invokes no shell command.
The shared guard first validates the selected report, expected bundle, canonical inputs, records, hashes, chronology, and counters.
A fresh destination still produces a CLI command from the active experiment config.
Incomplete or incompatible evidence stops before the CLI. Disabling reuse requires a fresh destination.
The CLI itself retains its unconditional existing-output rejection.

The original and corrected cells ran with HTTP client construction, model restoration, and runtime verification forbidden.
The corrected cell and standalone verifier passed without triggering those guards.
No training, GPU use, new model inference, or final-test observation read occurred.

## Validation

The economical synthetic selection passes 474 tests. Ruff and whitespace checks pass.
Coverage includes forged hashes with invalid records, strict report types, bounded reads, symlinks, and complete-versus-failed evidence.
Tests also cover JSON storage expansion without changing HTTP wire limits.
Recording-shell tests exercise notebook 50's actual cell with cached, disabled, fresh, and explicit-no-reuse cases.
The fresh case uses an alternate config and never executes a process.
Notebooks 50 and 51 pass fresh-kernel report-only execution with operation cells skipped.
Both source notebooks remain output-free, and setup and operation flags remain false.

## Scope

These checks establish aggregate consistency of saved local evidence. They do not authenticate it against a trusted signature.
Token-free records omit HTTP ownership envelopes and exact request-to-record associations.
The report also omits its HTTP origin. No current service address, executable, device, or model state is independently attested.
The server integrity fields remain claims. Notebook 49 retains the separate CPU numerical parity evidence.
