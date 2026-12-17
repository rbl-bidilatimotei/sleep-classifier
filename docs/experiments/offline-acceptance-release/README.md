# Offline acceptance release record

This record identifies the reviewed CPU acceptance handoff. The ZIP contains the JSON report,
the static HTML page, and the checksum manifest. It combines saved replay, lifecycle, idle-expiry,
and response-loss evidence.

| Item | Recorded value |
| --- | --- |
| ZIP | `acceptance-c3237c9.zip` |
| Report generator | `c3237c9` |
| Baseline CPU runtime | `754533ad9492` |
| Recovery audit CPU runtime | `3e274662d0e2` |
| Acceptance report schema | `1.2.0` |

The two runtime revisions describe the original service runs. The report generator assembled their
saved evidence. Both runs identify the same checkpoint digest. The full revisions, artifact hashes,
and saved source hashes are in [release.json](release.json).

## Producer checklist

1. Check out the selected report-generator revision with its saved acceptance inputs.
2. Run the [direct ZIP export](../../offline-acceptance-handoff.md#export-a-zip-in-one-command).
3. Compare the ZIP and manifest digests with the release record.
4. Send the ZIP and direct the reviewer to the release record in the reviewed repository.

## Reviewer checklist

1. Obtain the ZIP from the producer and the release record from the reviewed repository.
2. Set `archive` to the received ZIP path and run the commands below from the repository root.
3. Open `index.html` after verification.
4. Check the baseline and recovery runtime labels against the table.
5. Check the recovery result for 76 control requests, 77 fault requests, one retry, and zero duplicates.

```bash
archive=/path/to/acceptance-c3237c9.zip
release=docs/experiments/offline-acceptance-release/release.json

python3 -S - "$release" "$archive" <<'PYVERIFY'
import hashlib
import json
import sys
from pathlib import Path

record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
with Path(sys.argv[2]).open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if digest != record["artifact"]["sha256"]:
    raise SystemExit("ZIP SHA-256 differs from the release record")
print(f"ZIP SHA-256 verified: {digest}")
PYVERIFY
expected=$(python3 -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifact"]["manifest_sha256"])' "$release")
PYTHONPATH="$PWD/src" python3 -S -m sleep_classifier.acceptance_handoff \
  "$archive" --expected-manifest-sha256 "$expected"
```

## Verification result

A fresh export from the merged report generator matched the reviewed ZIP byte for byte.
A clean clone at that revision verified the transferred archive with site packages disabled.
The receiver used the ZIP and repository source files. The archive is a local handoff artifact.
The recorded pass covers the saved service checks and transfer integrity. The final test remains reserved.
