# Offline acceptance handoff

The handoff packages the verified acceptance JSON and HTML for another reviewer.
It contains exactly three files.

| File | Purpose |
| --- | --- |
| `report.json` | Machine-readable acceptance results and source provenance |
| `index.html` | Static acceptance page |
| `checksums.json` | Versioned SHA-256 digests and byte counts for both payloads |

## Export a ZIP in one command

Use the checkout that has the saved acceptance input files.
Pass a fresh ZIP destination.

```bash
uv run --locked --no-sync --group service --extra cpu python \
  -m sleep_classifier.service_acceptance_report \
  --config configs/service-acceptance-report-recovery.yaml \
  --run --handoff-zip artifacts/acceptance-handoff/run-02.zip
```

The command verifies the saved evidence and seals the JSON and HTML in a private stage.
It publishes one ZIP and prints the manifest digest for the recipient.
The ZIP bytes match the two-step workflow below for identical inputs.

## Export a directory

Use the checkout that has the saved acceptance input files.
Pass a fresh output directory to publish the three files together.

```bash
uv run --locked --no-sync --group service --extra cpu python \
  -m sleep_classifier.service_acceptance_report \
  --config configs/service-acceptance-report-recovery.yaml \
  --run --handoff --output artifacts/acceptance-handoff/run-01
```

The exporter validates the same inputs as the [offline acceptance report](acceptance-recovery-evidence.md).
Identical verified inputs produce identical handoff bytes. The checksum manifest contains no timestamps or local paths.

## Pack a single file

Use the verifier module to pack the completed handoff directory.

```bash
PYTHONPATH="$PWD/src" python3 -S -m sleep_classifier.acceptance_handoff \
  artifacts/acceptance-handoff/run-01 \
  --pack artifacts/acceptance-handoff/run-01.zip
```

The command verifies the directory before it writes a fresh ZIP.
The ZIP contains the original three files with a fixed entry order, timestamps, and permissions.
Identical handoff files produce identical ZIP bytes.
The printed digest identifies the same checksum manifest in either format.

## Verify from a clean checkout

Copy the complete handoff directory or the ZIP to the receiving machine.
Use Python 3.11 or later from the repository root.
Run the verifier before opening the page.

```bash
PYTHONPATH="$PWD/src" python3 -S -m sleep_classifier.acceptance_handoff \
  /path/to/received-handoff.zip
```

The verifier uses the Python standard library. It reads ZIP entries directly in memory.
Use the directory path in the same command to verify an unpacked handoff.
The command prints the verified manifest SHA-256. It rejects missing or extra files, links, changed payloads, and malformed manifests.
ZIP verification accepts the stored regular-file entries produced by the packer.
A failed check exits with a nonzero status.

For a sender-bound check, obtain the expected manifest SHA-256 through your established handoff channel.
Pass it with `--expected-manifest-sha256`.
A manifest supplied with the files detects damaged transfers. A separately obtained digest also detects replacement of the manifest.
The verification checks transfer integrity. The report retains the findings and scope of the original evidence review.
