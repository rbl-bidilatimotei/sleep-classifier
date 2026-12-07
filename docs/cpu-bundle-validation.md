# Frozen CPU bundle validation and Docker inference

This workflow validates the fixed seed-42 fold-01 model on CPU.
It restores saved weights, scaling, imputation, and causal history rules. It does not fit or train anything.
The reference is the existing recorded MPS validation output. No new MPS execution is needed.
Only cached development features are used. Raw sensors and the final-test observations remain outside the workflow.

## Contracts

The original bundle contract `1.0.0` stays MPS-only.
The new CPU manifest contract `1.1.0` retains the same model, features, and four bundle files.
Prepared-epoch and raw-event API contracts remain `1.0.0`.
The loader selects the declared validated backend. An explicitly different device is rejected; no automatic fallback occurs.
Exact runtime revision, file checksums, symlink restrictions, and checkpoint checks remain mandatory.

CPU publication requires two full-fold comparisons: the sanitized checkpoint, followed by the restored packaged checkpoint.
Both must preserve every class decision, history length, and reset reason.
Maximum absolute probability difference must stay at or below 2e-6 against the recorded MPS outputs.
Both passes require unchanged weights and buffers, evaluation mode, and no gradients.
The second pass must reproduce the first pass's accepted evidence.

The CPU manifest records the measured results, validation platform, packaged checkpoint hash, and reference CSV hash.
It also hashes canonical label-free replay rows. This binds later container checks to the exact validated inputs and expected responses.
Replay rows contain predicted probabilities, not ground-truth sleep labels.
The exporter checks source and runtime identity again before exclusive publication.
It never overwrites an existing bundle or verification record.

The manifest records a tested CPU backend and platform. It is not a certificate for every OS, processor, or PyTorch build.
The separate Linux probe establishes evidence for its actual container platform.

## Export a CPU bundle

Use a clean committed checkout at the intended runtime revision:

```bash
uv sync --locked --inexact --group service --group notebook --extra cpu
uv run --locked --no-sync python -m sleep_classifier.bundle_export \
  --config configs/cpu-service-bundle.yaml --export
```

The YAML explicitly selects CPU. Legacy export configs without `device` keep their original MPS behavior.
The default CPU identifier is `motion-seed42-fold01-cpu-v1.1`.
Use a new identifier and matching service config for an intentional repeat after source changes.
Keep earlier exports and their matching runtime wheels.

Notebook 49 explains this workflow and defaults to inspection only.
Enable its export or Docker flags explicitly when ready. Neither flag runs training or GPU inference.
The default operator output is separate from engineering preflight artifacts.

## Prepare a readable deployment copy and replay

The original bundle can retain its private directory permissions.
Prepare a separate copy for the image's unprivileged user, without changing the original:

```bash
uv run --locked --no-sync python - <<'PY'
from pathlib import Path
from sleep_classifier.bundle_deployment import CPUBundleDeployment
from sleep_classifier.bundle_export import EvaluationBundleExporter
from sleep_classifier.cpu_replay_probe import CPUReplayProbe

exporter = EvaluationBundleExporter(Path("configs/cpu-service-bundle.yaml"))
exporter.read_existing()
output = Path("artifacts/cpu-container-validation")
output.mkdir(parents=True, exist_ok=True)
CPUReplayProbe.create_replay(exporter.output_dir, exporter.source.fold_dir, output / "replay.json")
CPUBundleDeployment(exporter.output_dir, output / "bundle").prepare()
PY
```

These destinations must be fresh. The deployment copy contains only the four verified bundle files.
Files have read-only permissions. The directory permits traversal by the non-root container user.
The prepared replay contains cached development features and recorded model outputs. Keep it outside Git and the Docker build context.
Its manifest, reference CSV, canonical row hash, and complete epoch count must match the CPU bundle.

## Build the matching image and verify Linux inference

Build the wheel and image at the same commit used for the export:

```bash
uv build --wheel --out-dir dist
docker build --tag sleep-classifier:cpu .
docker run --rm --read-only --tmpfs /tmp \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --mount "type=bind,source=$PWD/artifacts/cpu-container-validation/bundle,target=/bundle,readonly" \
  --mount "type=bind,source=$PWD/artifacts/cpu-container-validation/replay.json,target=/replay.json,readonly" \
  sleep-classifier:cpu python -m sleep_classifier.cpu_replay_probe \
    --bundle /bundle --replay /replay.json
```

The probe restores the copied CPU bundle using the installed runtime identity.
It checks the complete replay against the recorded MPS probabilities with the same acceptance policy.
It rejects altered replay rows before inference, and checks bundle identity before and after inference.
It reports platform, numerical parity, histories, resets, and frozen-state integrity.
The container needs neither original prepared caches, raw data, source modules, nor Git.
No model bundle or dataset is included in the image build context.

## Serve predictions

After the full Linux probe passes, start the service with the same image and deployment copy:

```bash
docker run --rm --read-only --tmpfs /tmp \
  --publish 127.0.0.1:8000:8000 \
  --env SLEEP_SERVICE_CONFIG=/run/service.yaml \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --mount "type=bind,source=$PWD/artifacts/cpu-container-validation/bundle,target=/bundle,readonly" \
  --mount "type=bind,source=$PWD/configs/service-cpu-container.yaml,target=/run/service.yaml,readonly" \
  sleep-classifier:cpu
```

In another terminal:

```bash
curl -i -sS -w '\n' http://127.0.0.1:8000/readyz
```

Expect HTTP 200 and `{"ready":true,"reason":null}` for the verified compatible CPU bundle.
Use the 76-record HTTP replay in the [service testing guide](service-testing.md#replay-the-synthetic-session-over-http).
It must produce two predictions, one skipped epoch, and a successful finish.
The synthetic example contains no targets, so those classes provide no accuracy estimate.
Keep one worker and the existing ownership, sequence, expiry, and cancellation rules.
The model, feature definitions, and reserved test policy do not change.

## MPS and containers

The [2026-11-27 research](research/docker-mps-2026-11-27.md) replaces the earlier blanket statement about Docker and Mac GPUs.
Stock Docker Desktop and OrbStack do not document native PyTorch MPS inside ordinary Linux containers.
Native macOS MPS remains available through the original validated bundle path.
A container can call a native MPS worker over HTTP. That is a separate deployment arrangement.
Lighter implements a PyTorch operator bridge to host MPS, but its reviewed version and model coverage need project-specific validation.
Docker Model Runner supports Mac Metal for supported model families; it is not a direct loader for our checkpoint.
No GPU path was executed, installed, or certified in this milestone.

The [measured preflight](experiments/cpu-bundle-validation-2026-11-27/README.md) passes all 4,587 epochs and Docker HTTP predictions.
