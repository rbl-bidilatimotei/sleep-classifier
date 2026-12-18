# Sleep classifier

A learning project for causal sleep-stage classification from wrist motion,
heart rate, and historical steps, using small PyTorch models in a later milestone.

## Reviewer demo

Open the [reviewer demo guide](docs/demo/README.md) to explore the frozen development
results and the verified CPU service recovery audit offline.
Use the [deployment and API readiness review](docs/deployment-readiness.md) for the operator decision and release gates.
Use the [final CPU handoff](docs/final-cpu-handoff.md) to verify the retained service and rehearse rollback.

## Status

The cohort audit, causal feature preparation, and first baseline comparison are complete.
Training uses 23 participants, validation uses three, and the final three test participants remain reserved.
Class-weighted logistic regression improves REM recall but lowers accuracy and macro-F1 in this experiment.
See the [graphical comparison](docs/experiments/class-weighted-baseline-2026-11-02/README.md) and [interpretation](docs/class-weighted-experiment.md).

![Measured validation confusion matrices](docs/experiments/class-weighted-baseline-2026-11-02/confusion_matrices.png)

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone this
repository, and run these commands from the checkout root:

```bash
git clone https://github.com/rbl-bidilatimotei/sleep-classifier.git
cd sleep-classifier
uv sync --locked --group notebook
uv run --locked python -m sleep_classifier.data download --config configs/explore.yaml
uv run --locked python -m sleep_classifier.data audit --config configs/explore.yaml
uv run --locked jupyter lab notebooks/01_data_exploration.ipynb
```

The download fetches one participant's four modalities and dataset license.
It verifies publisher SHA-256 hashes, reuses verified files, and rejects corrupted
existing files. The manifest itself is obtained over HTTPS, not independently signed.
Audit outputs go to `artifacts/audits/1066528.json`. YAML paths resolve relative to
that YAML file, so commands also work with an absolute `--config` path from elsewhere.
The package is installed editable by uv; no notebook `sys.path` hacks are needed.

For a fresh-kernel execution without opening Jupyter:

```bash
uv run --locked python scripts/execute_notebook.py
```

The executed HTML report is saved under `artifacts/notebooks/`; the source notebook
stays output-free. This runner explicitly uses the active Python interpreter.

## Tests and formatting

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Tests use synthetic files and mocked network responses; no dataset download is
needed. They cover malformed data, preserved ordering, duplicate detection,
missing step coverage, checksum failures, atomic downloads, and config paths.

## Notebooks and Colab

Notebooks explain experiments and call package functions. Reproducible shell
operations use module names, for example:

```python
!uv run --project /path/to/sleep-classifier --locked python -m sleep_classifier.data audit --config /path/to/sleep-classifier/configs/explore.yaml
```

`python -m` takes a dotted module name, not a filesystem path. A standalone script
instead uses `uv run python scripts/execute_notebook.py`.

Open [00_remote_setup.ipynb](notebooks/00_remote_setup.ipynb) in Colab.
Select a branch or tag that contains the required project files.
Run the numbered cells in order. Inspect each result before continuing.
Separate cells handle checkout, dependencies, download, audit, exploration, and report display.
The notebook displays the executed report as HTML.
Existing checkouts remain unchanged. Their current commit must match the selected local reference.

Colab uses a separate notebook kernel. The setup notebook runs project code through uv subprocesses.
It does not install the project dependencies into the Colab kernel.
Use local Jupyter for direct interactive imports in `01_data_exploration.ipynb`.
The Colab workflow still requires validation in an actual Colab runtime.

## Working branches and preparation

Use a working branch for each agreed change. Submit a pull request to `main`.
The primary agent owns design decisions and reviews delegated implementation work.
Smaller models can implement bounded tasks with explicit file ownership and checks.

Read [preparation decisions](docs/preparation-decisions.md) before the next milestone.
The document separates observed facts from proposed rules.
Coverage thresholds and label boundaries remain unresolved.

## Layout

```text
configs/explore.yaml            # Active data settings
src/sleep_classifier/data.py    # Shared ingestion, audit, and CLI
notebooks/00_remote_setup.ipynb # Colab command workflow
notebooks/01_data_exploration.ipynb
scripts/execute_notebook.py     # Reproducible fresh-kernel runner
tests/                        # Synthetic unit tests (no network)
docs/                          # Protocol, sources, session findings
data/raw/                     # Immutable source data, ignored by Git
artifacts/                    # Generated reports/notebooks, ignored by Git
```

Model/training/augmentation configs will accompany their implementations. We use
one authoritative `AGENTS.md`; `CLAUDE.md` imports it. Dependencies are locked in
`uv.lock`; Docker is deferred until the training workflow is established.

## Data attribution

[PhysioNet sleep-accel v1.0.0](https://physionet.org/content/sleep-accel/1.0.0/):
Walch, O. (2019), [DOI 10.13026/hmhs-py35](https://doi.org/10.13026/hmhs-py35).
Dataset license: Open Data Commons Attribution License v1.0; downloaded as
`data/raw/sleep-accel/1.0.0/LICENSE.txt`.

Original study: Walch et al., *Sleep stage prediction with raw acceleration and
photoplethysmography heart rate data derived from a consumer wearable device*,
SLEEP (2019), [DOI 10.1093/sleep/zsz180](https://doi.org/10.1093/sleep/zsz180).

## Preparation analysis

Open [notebook 02](notebooks/02_coverage_and_steps.ipynb) to inspect duplicate removal, epoch coverage, and step history.
Read [session 2](docs/session-02.md) for observed results and the label-boundary assumption.

```bash
uv run --locked python -m sleep_classifier.analysis --config configs/explore.yaml
uv run --locked --group notebook python scripts/execute_notebook.py --notebook notebooks/02_coverage_and_steps.ipynb
```

This analysis covers one development participant. The cohort audit and threshold selection remain subsequent work.

## Cohort readiness

Read [session 3](docs/session-03.md) for eligibility rules, frozen participant splits, and baseline coverage limits.
Open [notebook 03](notebooks/03_cohort_readiness.ipynb) for development-only coverage plots.
Run the reproduction commands in session 3 before opening the notebook on a fresh checkout.
The cohort archive requires about 550 MB of network transfer and 2.2 GB of extracted storage.
The baseline uses 23 training, three validation, and three untouched test participants after two integrity exclusions.

## Causal feature preparation

Open [notebook 04](notebooks/04_causal_features.ipynb) to inspect the six baseline features and sequence boundaries.
Read [session 4](docs/session-04.md) for target mapping, generated row counts, and preparation limits.

```bash
uv run --locked python -m sleep_classifier.prepare --config configs/prepare.yaml
uv run --locked --group notebook python scripts/execute_notebook.py --notebook notebooks/04_causal_features.ipynb
```

Preparation writes training and validation CSVs only. Fit any scaler on eligible training rows in the next milestone.

## First baseline: run training yourself

Open [notebook 05](notebooks/05_baseline_experiment.ipynb) for setup, preparation, and explicit training controls.
Read [session 5](docs/session-05.md) before running the first experiment.
The original reference was run by Timo. The weighted comparison was run under explicit authorization.

```bash
uv sync --locked --group baseline --group notebook
uv run --locked --group baseline python -m sleep_classifier.baseline --config configs/baseline.yaml --train
```

The report runner saves HTML only and skips the notebook's tagged training cell.

## Measured baseline results

Timo's first local run achieved 56.08% validation accuracy and 0.3045 macro-F1 with logistic regression.
REM recall was 1.96%. See [the measured results and limitations](docs/baseline-results.md).
The baseline is a reference experiment, not a useful final sleep-stage classifier.
Training logs now show stages, row counts, elapsed time, and the completed optimizer iteration count.
Logistic regression uses optimizer iterations rather than training epochs.

## Result files and graphical reports

`artifacts/` is ignored because it contains generated models, prediction tables, and full HTML reports.
These files can be rebuilt and can become large. The ignore rule does not apply to `docs/experiments/`.
Selected measured summaries and compact PNG figures are tracked there for viewing directly on GitHub.
Raw sensor data remains excluded from Git.

Open [notebook 06](notebooks/06_class_weighted_comparison.ipynb) to inspect the saved comparison.
The report module creates confusion matrices, per-class scores, standardized coefficients, and chronological prediction ribbons.

## First GRU: measured local run

Read the [first GRU experiment](docs/first-gru-experiment.md) and open [notebook 07](notebooks/07_causal_gru.ipynb).
It uses the same six features with at most ten epochs of causal context and 32 hidden units.
The first local CPU run reached 56.69% accuracy and 0.4760 macro-F1 on validation data.
See the [measured results](docs/experiments/first-gru-2026-11-03/README.md).

```bash
uv sync --locked --group gru --group notebook
uv run --locked --group gru --group notebook python -m sleep_classifier.gru_training --config configs/gru.yaml --check
```

Run the notebook's explicitly enabled training cell when ready. The final test set remains reserved.

## Local GRU follow-up

Auto device selection now supports CUDA, Apple MPS, and CPU.
Use [notebook 08](notebooks/08_gru_followup.ipynb) to inspect or launch five controlled comparisons.
Read the [experiment plan](docs/gru-followup.md) and [OPAL assessment](docs/reactive-optimizer-assessment.md).
The suite requires explicit `--train`; report generation does not train.

The [measured follow-up results](docs/experiments/gru-followup-2026-11-04/README.md)
compare restored best checkpoints. Patience twelve reached 0.5001 validation macro-F1.
These five trials used plain Adam. OPAL was tested separately on synthetic data only.

See the [project roadmap](docs/roadmap.md) for the next experiment and later Docker, FastAPI, CI, and delivery milestones.

Use [notebook 09](notebooks/09_gru_seed_comparison.ipynb) for the next [paired seed comparison](docs/gru-seed-comparison.md).
It prepares six operator-run Adam fits: two recipes across three shared seeds.

The [shared-seed results](docs/experiments/gru-seeds-2026-11-04/README.md) show a mean patience gain of 0.0080 macro-F1, driven by seed 42.

Use [notebook 10](notebooks/10_opal_pilot.ipynb) for the optional [Codex-powered OPAL pilot](docs/opal-pilot.md).
Live training requires a separate explicit opt-in; the default report runs preflight only.

The [first OPAL pilot diagnostics](docs/experiments/opal-pilot-2026-11-05/README.md) distinguish failed agent decisions from successful training.
Notebook 10 includes full status reporting and a [pinned-CLI retry](docs/opal-compatibility-notes.md).

The [successful OPAL retry](docs/experiments/opal-retry-2026-11-05/README.md) applied an optimizer change and reached 0.4836 macro-F1.
OPAL remains optional; the next experiment uses conventional Adam and grouped participant validation.

The next [grouped development experiment](docs/grouped-validation.md) is prepared in [notebook 11](notebooks/11_grouped_validation.ipynb).
Read the [learning review](docs/learning-review.md) for the evidence and open questions so far.

Start with the [project overview](docs/project-overview.md) for the full problem, experiment history, and engineering direction.
The [completed grouped GRU results](docs/experiments/gru-grouped-2026-11-06/README.md) provide the next architecture comparison reference.

Use [notebook 12](notebooks/12_transformer_comparison.ipynb) for the completed [small causal Transformer comparison](docs/transformer-experiment.md).
It reuses the grouped GRU folds and the shared trainer; paired reporting checks exact held-out epoch alignment.

The [measured Transformer results](docs/experiments/transformer-grouped-2026-11-09/README.md) record paired development gains and participant trade-offs.

The completed [controlled capacity experiment](docs/transformer-capacity.md) is available in [notebook 13](notebooks/13_transformer_capacity.ipynb).
It compares width 32 against the completed width-16 Transformer. Training remains explicitly opt-in.

The [capacity results and training curves](docs/experiments/transformer-capacity-2026-11-09/README.md) show losses across all five folds.

Use [notebook 14](notebooks/14_transformer_training_budget.ipynb) for the completed [width-16 training-budget experiment](docs/transformer-training-budget.md).
It tests forty epochs and patience twelve on the same development folds. Training remains explicitly opt-in.

The [measured budget results](docs/experiments/transformer-budget-2026-11-09/README.md) record REM gains and the remaining class trade-offs.

Use [notebook 15](notebooks/15_transformer_budget_seeds.ipynb) for the completed [shared-seed budget replication](docs/transformer-budget-seeds.md).
It reuses seed 42 and prepares both budgets for seeds 43 and 44. Training stays opt-in.

The [measured three-seed results](docs/experiments/transformer-budget-seeds-2026-11-10/README.md) record repeatable development gains and their checkpoint-selection limit.
Shared trainer messages now use the architecture-neutral logger sleep_classifier.neural_training.

Use [notebook 16](notebooks/16_transformer_context.ipynb) for the completed [context-ten versus context-thirty experiment](docs/transformer-context.md).
It reuses the measured context-ten reference and prepares five new fits. Training stays explicitly opt-in.

The [measured context results](docs/experiments/transformer-context-2026-11-10/README.md) record five-fold macro-F1 gains, Wake/Deep improvements, and a REM trade-off.

Use [notebook 17](notebooks/17_transformer_context_seeds.ipynb) for the completed [shared-seed context-thirty replication](docs/transformer-context-seeds.md).
It reuses every measured context-ten reference and trains only context-thirty seeds 43 and 44. Training stays opt-in.

The [measured context replication](docs/experiments/transformer-context-seeds-2026-11-11/README.md) records gains across all three seeds and the regularization question.

Use [notebook 18](notebooks/18_transformer_dropout.ipynb) for the completed [context-thirty dropout comparison](docs/transformer-dropout.md).
It tests residual/feedforward dropout 0.1 versus 0.2 with natural sampling unchanged. Training stays explicitly opt-in.

The [measured dropout results](docs/experiments/transformer-dropout-2026-11-11/README.md) record modest class-score gains, lower NLL, and the remaining generalization gap.

Use [notebook 19](notebooks/19_transformer_dropout_seeds.ipynb) for [shared-seed dropout replication](docs/transformer-dropout-seeds.md).
It reuses all measured dropout-0.1 references and trains only dropout-0.2 seeds 43 and 44. Training stays opt-in.

The [completed dropout replication](docs/experiments/transformer-dropout-seeds-2026-11-11/README.md) records small three-seed macro-F1 and NLL gains with mixed class effects.
The [notebook 19 guide](docs/notebook-19-guide.md) explains each cell, NLL, and the focused epoch-fourteen investigation.
Optional checkpoint replay verifies saved predictions without fitting or optimization.

Use [notebook 20](notebooks/20_transformer_diagnostics.ipynb) for the [instrumented seed-42 repeat](docs/transformer-diagnostics.md).
It prepares original folds 01 and 04 with the measured recipe unchanged. Training stays explicitly opt-in.
Each code cell explains what it does and why. Per-epoch evidence supports local reports and matched prediction comparisons.

The [measured diagnostic repeat](docs/experiments/transformer-diagnostics-2026-11-12/README.md) reproduces both original trajectories exactly.
It identifies class/participant loss spikes and worsening true-class probabilities on persistent errors.

Use [notebook 21](notebooks/21_transformer_learning_rate.ipynb) for the [fixed-recipe learning-rate diagnostic](docs/transformer-learning-rate.md).
It reuses the completed instrumented reference and prepares only learning rate 0.0003 on the same two folds.

The [measured learning-rate comparison](docs/experiments/transformer-learning-rate-2026-11-12/README.md) improves NLL but loses mean macro-F1 and REM/Deep recall.
The proposed next diagnostic retains initial learning rate 0.001 and tests a plateau schedule.

Use [notebook 22](notebooks/22_transformer_plateau.ipynb) for the [plateau scheduler diagnostic](docs/transformer-plateau.md).
It starts at 0.001 and reduces the rate after validation macro-F1 plateaus, with all other controls fixed.

The [measured scheduler comparison](docs/experiments/transformer-plateau-2026-11-12/README.md) improves NLL and smoothness but loses stage-detection scores.
The next proposal returns to representation learning with a small causal patch encoder.

Use [notebook 23](notebooks/23_causal_patch_transformer.ipynb) for the [small causal patch architecture comparison](docs/causal-patch-transformer.md).
It reuses the full five-fold constant-rate reference and prepares five new patch-model fits.

The [measured patch comparison](docs/experiments/causal-patch-transformer-2026-11-13/README.md) improves mean fold macro-F1 by 0.01334 and REM precision/recall/F1.
The next proposal replicates the unchanged patch recipe across seeds 43 and 44 before further tuning.

Use [notebook 24](notebooks/24_patch_transformer_seeds.ipynb) for the [shared-seed patch replication](docs/patch-transformer-seeds.md).
It reuses every measured reference and seed 42, preparing only patch candidates for seeds 43 and 44.

The [measured patch seed replication](docs/experiments/patch-transformer-seeds-2026-11-13/README.md) confirms mean macro-F1 and REM gains at all three seeds.
Patch size three is the working development reference; the next proposal tests finer two-epoch patches.

Use [notebook 25](notebooks/25_patch_size_comparison.ipynb) for the [two-epoch versus three-epoch patch comparison](docs/patch-size-comparison.md).
It reuses seed-42 patch-size-three results and prepares five candidate fits with every other setting fixed.
Short-history and stage-transition reports expose the remaining temporal weaknesses. Training stays opt-in.

The [measured patch-size comparison](docs/experiments/patch-size-comparison-2026-11-13/README.md) loses mean fold macro-F1 by 0.00773.
REM recall/F1 improve, but Deep F1 and selected pooled NLL worsen. Retain patch size three as the working reference.

Use [notebook 26](notebooks/26_patch_adamw.ipynb) for the [fixed-recipe AdamW weight-decay experiment](docs/patch-adamw.md).
CPU and MPS zero-decay controls match exactly on twenty synthetic updates. Participant training stays opt-in.

The [measured AdamW comparison](docs/experiments/patch-adamw-2026-11-16/README.md) gains only 0.00075 mean fold macro-F1.
Accuracy falls slightly, while selected NLL improves with checkpoint-selection effects. Retain the original Adam reference.

Use [notebook 27](notebooks/27_patch_label_smoothing.ipynb) for the [training-only label-smoothing experiment](docs/patch-label-smoothing.md).
It reuses the original Adam/P3 reference and trains five smoothing-0.05 candidates. Evaluation NLL stays unsmoothed.

The [measured label-smoothing comparison](docs/experiments/patch-label-smoothing-2026-11-16/README.md) gains accuracy but loses mean fold macro-F1.
Retain the original unsmoothed Adam/P3 recipe. The next proposal audits causal feature information before further tuning.

Use [notebook 28](notebooks/28_causal_feature_audit.ipynb) for the [causal feature audit and local evaluation view](docs/causal-feature-audit.md).
It aligns four saved recipes, audits development-only causal diagnostics, and links a standalone offline dashboard.
The [measured findings](docs/experiments/causal-feature-audit-2026-11-17/README.md) identify 3,086 persistent Deep/REM-to-Light targets and a motion-cadence caveat.
No model training or final-test observation reads occur in this milestone.

Use [notebook 29](notebooks/29_window_local_heart_rate.ipynb) for the [window-local heart-rate ablation](docs/window-local-heart-rate.md).
It adds past-relative deviation and availability inside the existing thirty-epoch window.
Reuse the five original Adam/P3 reference folds. Train five candidates locally through the explicit training gate.
The local seed-42 run is complete. The final test stays reserved.

The [completed HR feature comparison](docs/experiments/window-local-heart-rate-2026-11-17/README.md) improves mean fold macro-F1 by 0.01316 and pooled REM F1 by 0.05020.
Four folds improve macro-F1, with the largest gain on fold 01. Wake F1 and transition scores decline.
Repeat the unchanged candidate with seeds 43 and 44 before replacing the original reference.

The [HR feature seed replication](docs/window-local-hr-seeds.md) is prepared in [notebook 30](notebooks/30_window_local_hr_seeds.ipynb).
It reuses all three original-P3 references and the completed seed-42 HR candidate.
Only candidate seeds 43 and 44 require training: ten fresh fits, with the remaining recipe fixed.

The [completed HR seed replication](docs/experiments/window-local-hr-seeds-2026-11-18/README.md) improves mean fold macro-F1 at all three seeds.
The mean seed effect is +0.01834. REM improves consistently; Wake F1 declines consistently.
Use the combined HR recipe as the working development reference. Next, test an availability-only control at fixed model shape.

The [availability-only control](docs/hr-availability-control.md) is prepared in [notebook 31](notebooks/31_hr_availability_control.ipynb).
It reuses the full-HR seed-42 result and zeros the deviation channel while preserving eight channels and 2,852 nominal parameters.
Timo trains five fresh controls locally; the remaining recipe stays fixed.

The [completed availability-only control](docs/experiments/hr-availability-control-2026-11-18/README.md) loses mean fold macro-F1 by 0.01929.
This supports retaining explicit HR deviation, with Wake and transition trade-offs.
Next, test deviation alone by zeroing availability while retaining the same model shape.

The [deviation-only control](docs/hr-deviation-only.md) is prepared in [notebook 32](notebooks/32_hr_deviation_only.ipynb).
It zeros availability, retains deviation, and reuses the full-HR seed-42 reference.
Only five fresh candidate fits are needed; the remaining recipe stays fixed.

The [completed deviation-only control](docs/experiments/hr-deviation-only-2026-11-18/README.md) loses mean fold macro-F1 by 0.00577.
Higher REM/Deep recall comes with lower precision; Light loses correct predictions.
Retain both HR channels and replicate the same smaller, mixed effect with seeds 43 and 44.

The [availability-flag seed replication](docs/hr-deviation-only-seeds.md) is prepared in [notebook 33](notebooks/33_hr_deviation_only_seeds.ipynb).
Reuse all full-HR references and the measured seed-42 deviation-only candidate.
Only candidate seeds 43 and 44 need training: ten fresh fits, with all other settings fixed.

The [completed flag replication](docs/experiments/hr-deviation-only-seeds-2026-11-18/README.md) has a small mean macro-F1 loss of 0.00231 after availability removal.
Keep both HR channels as the working default. Stop flag masking and next test the strictly past HR reference timescale.

The [HR reference-horizon experiment](docs/hr-history-horizon.md) is prepared in [notebook 34](notebooks/34_hr_history_horizon.ipynb).
It compares twenty versus ten strictly previous epoch means within the same thirty-epoch raw window.
Keep both HR channels and all model/training controls fixed. Timo runs five new candidate fits locally.

The [completed twenty-epoch HR comparison](docs/experiments/hr-history-20-2026-11-19/README.md) loses mean fold macro-F1 by 0.00201.
Retain the ten-epoch full-HR reference. Next, audit cadence-aware motion diagnostics before model integration.

The [fixed-lag motion audit](docs/motion-grid-audit.md) is completed in [notebook 35](notebooks/35_motion_grid_audit.ipynb).
It adds sampling-aware diagnostics and optional support views without training a model or changing eligible targets.
Review cadence, staleness, support, and stage-error overlap before a later feature ablation.

The audit preserves all 22,708 targets; every target has a supported estimate. No model was trained.

Prepared: [fixed-lag motion ablation](docs/fixed-lag-motion-ablation.md) in notebook 36.
Reuse the full-HR ten-epoch reference; add one sensor channel and keep all other settings fixed.
Five development folds are prepared. Timo controls training; no candidate performance is available yet.

Reviewed: [fixed-lag motion results](docs/experiments/fixed-lag-motion-2026-11-20/README.md) improve mean fold macro-F1 by 0.00715, with CPU/MPS confounding.
Keep the full-HR reference. Recommend the same motion candidate on MPS before changing another setting.

Prepared: [MPS motion repeat](docs/fixed-lag-motion-mps.md) in notebook 37.
Repeat the identical seed-42 motion recipe on explicit MPS against the measured MPS reference.
Preserve the CPU run and all other controls. Five new fits remain operator-controlled.

Reviewed: [MPS motion results](docs/experiments/fixed-lag-motion-mps-2026-11-20/README.md) gain mean fold macro-F1 by 0.00680 at seed 42.
The fold effects are uneven, and selected NLL worsens. Recommend MPS seed-43/44 motion replication before another intervention.

Prepared: [MPS motion seed replication](docs/motion-mps-seeds.md) in notebook 38.
Reuse all three references and seed-42 motion. Train only ten new seed-43/44 candidate folds on explicit MPS.
Keep all other settings fixed and the final test reserved. Training remains operator-controlled.

Reviewed: [MPS motion seed results](docs/experiments/motion-mps-seeds-2026-11-20/README.md) improve primary macro-F1 at all three seeds.
Use motion as the working feature reference. Deep remains mixed, and partial-history performance declines.
Next: test a lower constant learning rate at seed 42, keeping the motion recipe and other controls fixed.

Prepared: [motion learning-rate comparison](docs/motion-learning-rate.md) in notebook 39.
Compare 0.0003 with the completed seed-42 MPS motion reference at 0.001.
Keep the forty-epoch cap and all other controls fixed. Five new fits remain operator-controlled.

Reviewed: [lower-rate motion results](docs/experiments/motion-learning-rate-2026-11-20/README.md) lose primary macro-F1 within forty epochs.
Keep LR0.001. Recommend a separate longer-budget test of LR0.0003 because three folds reach the cap.

Prepared: [motion training-budget follow-up](docs/motion-training-budget.md) in notebook 40.
Permit eighty epochs at LR0.0003, retaining patience twelve and every other optimization setting.
Compare the first forty epochs with the full new trajectory. Original notebook-39 weights are unavailable locally.
Historical findings remain preserved. Five fresh fits remain operator-controlled; the final test stays reserved.

Reviewed: [eighty-epoch budget results](docs/experiments/motion-training-budget-2026-11-23/README.md) partly close the lower-rate gap.
Mean fold macro-F1 gains 0.00459 against the prefix, but remains below LR0.001. No fold reaches eighty epochs.
Keep the working LR0.001 recipe. Next, audit chronological inference before another training sweep.

Prepared: [chronological inference audit](docs/chronological-inference.md) in notebook 41.
Replay the frozen LR0.001 motion checkpoints one completed epoch at a time and compare offline probabilities.
The full audit remains opt-in. A bounded MPS preflight passed; no new model training is needed.

Reviewed: [chronological inference results](docs/experiments/chronological-inference-2026-11-23/README.md) pass across all 22,708 development validation epochs.
The largest probability difference is 8.94e-7, with zero class disagreements and matched history/reset behavior.
Next, consolidate the model card and inference-bundle contract before raw-sensor integration or another training sweep.

Prepared: [research model card](docs/model-card.md) and [inference-bundle contract v1](docs/inference-bundle-contract.md).
The contract includes strict manifest and epoch request/response schemas, illustrative examples, and structural tests.
It defines evaluation-fold packaging and future loader checks. No exporter, deployment model, service, or new training is added.

Prepared: [evaluation-bundle exporter and loader](docs/evaluation-bundles.md) in notebook 43.
Export an explicitly selected research fold only after full saved-prediction parity. Load sanitized model bytes without the source artifact tree.
Bundles pin the runtime revision and preserve the evaluation-only role. No deployment fitting, training, or final-test evaluation is added.

Verified: [evaluation-bundle preflight](docs/experiments/evaluation-bundle-preflight-2026-11-24/README.md) preserves all 4,587 fold-01 class predictions.
A copied bundle also passes an isolated wheel check with source/cache/Git access blocked. No new model training occurred.

Verified: [notebook-43 operator export and loading](docs/experiments/evaluation-bundle-2026-11-24/README.md) preserves all 4,587 fold-01 predicted classes.
A matching-wheel check also preserves thirty-three synthetic responses with original inputs and Git blocked.
Metadata inspection remains available after later commits; actual loading retains the exact-runtime requirement.
Next: audit label-free raw-sensor preparation, including clock-based epochs, coverage, and history resets.
Offline eligibility currently uses scored-label availability. A live adapter must not use that ground-truth signal.
No new training or final-test evaluation is needed for this audit.

Verified: [label-free raw-sensor preparation audit](docs/label-free-sensor-audit.md) in notebook 44.
Six base features and six coverage measurements match on all 23,823 shared development epochs.
Fixed-lag motion matches exactly on 22,705 saved identities; three eligible tail epochs remain outside the conservative clock boundary.
Keeping covered unscored epochs changes 566 shared model contexts across fifteen participants. No model was loaded or trained.
Next: replay the frozen models with sensor-only eligibility and resets, then score shared development targets after prediction.
Keep the final test reserved. Restore saved fitted transforms; do not infer reset boundaries from labels.

Prepared: [frozen-model sensor-only replay](docs/sensor-only-replay.md) in notebook 45.
Keep the original five seed-42 MPS checkpoints and their saved fitted transforms.
Candidate selection and history resets use sensor fields only. Join scored targets after candidate prediction.
A fold-01 preflight reproduced all 4,587 legacy-control probabilities exactly without training.
Run the full five-fold replay locally to compare paired scores and disclose unscored predictions and tail exclusions.
The full-study output remains fresh, and the final test stays reserved.

Reviewed: [full sensor-only frozen replay](docs/experiments/sensor-only-replay-2026-11-25/README.md) passes all five legacy controls with exact probability agreement.
On 22,705 shared targets, accuracy rises by 0.1277 percentage points and pooled macro-F1 by 0.003528. REM F1 falls slightly.
All 177 changed class decisions occur within the 566 changed histories. The other 22,139 shared probabilities remain identical.
No training ran, fitted state stayed unchanged, and the final test remained reserved.
Next: implement a bounded raw-event adapter with explicit clock, completion, session-end, and late-event rules.
Use chunking parity and frozen predictions to verify the adapter before deployment services or further model tuning.

Prepared: [bounded raw-event adapter and audit](docs/raw-event-adapter.md) in notebook 46.
Per-stream watermarks close thirty-second epochs. Late events are rejected, exact duplicates are counted, and overflow raises without dropping data.
An explicit session end drains complete epochs and counts discarded tail events. Pending event queues have a fixed combined cap.
A thirty-epoch development preflight preserves batch features and frozen MPS predictions exactly for two chunk sizes.
The full twenty-six-participant audit remains opt-in. No model training or final-test observation reads are needed.

Reviewed: [full bounded raw-event adapter audit](docs/experiments/raw-event-adapter-2026-11-26/README.md) passes for twenty-six development participants and two chunk sizes.
All 24,738 epochs match batch preparation, and all 23,674 canonical frozen predictions match notebook 45 exactly.
Queue peaks are 2,131 and 3,026 events under the 8,192 cap. Every session conserves accepted events and closes cleanly.
No model, fitted transform, or test-set observation changed. This adds input parity evidence, not new accuracy results.
Next: a versioned, single-session JSONL inference runner combining the verified adapter and evaluation bundle, before network serving.

Prepared: [single-session raw-event inference](docs/raw-session-inference.md) in notebook 47.
A strict JSONL protocol connects the bounded adapter to the verified frozen evaluation bundle.
Synthetic inputs exercise prediction, coverage skips, explicit finish, and model integrity.
No training or final-test observations are part of this milestone.

Reviewed: [notebook-47 operator session](docs/experiments/raw-session-2026-11-26/README.md) passes export and synthetic inference.
All 4,587 fold-01 class decisions match, and the matching wheel reproduces all five synthetic response records exactly.
The session emits two predictions, one coverage skip, and a clean finish with unchanged model state.
Next: economical synthetic CI, then a local FastAPI session interface with explicit lifecycle and resource limits.
Keep the model fixed and the final test reserved.

Prepared: [economical CI and local HTTP service](docs/local-service-and-ci.md).
One CPU job checks lint, selected synthetic contracts, and exact-revision wheel contents. Docker health checks are manual.
A single-worker FastAPI interface adds session ownership, event sequencing, expiry, and cancellation around the unchanged runner.
The default container serves health checks without a bundle. Validated Linux CPU inference remains a separate milestone.
No datasets, training, or GPU inference are part of this work. Keep the final test reserved.

Use the [service testing procedure](docs/service-testing.md) before submitting HTTP events.
The default process is live without a model and intentionally returns readiness 503.

Prepared: [CPU bundle validation and Docker inference](docs/cpu-bundle-validation.md).
The frozen CPU export compares full development-fold probabilities, classes, histories, and resets with saved MPS outputs.
A separate CPU manifest records measured parity and binds a label-free replay for Linux container checks.
MPS alternatives are documented in the [container research](docs/research/docker-mps-2026-11-27.md).
Keep the model fixed, the final test untouched, and training and GPU execution disabled.

Verified: [frozen CPU and Docker inference](docs/experiments/cpu-bundle-validation-2026-11-27/README.md).
Both native and Linux CPU preserve all 4,587 recorded MPS class decisions within the 2e-6 probability tolerance.
Docker FastAPI reports ready and completes the synthetic raw-event session with two predictions and one coverage skip.
No training, GPU execution, or final-test observation reads occurred.

Reviewed: [notebook-49 operator export and replay](docs/experiments/cpu-bundle-validation-2026-12-07/README.md).
All 4,587 class decisions, histories, and resets match the saved reference. Native and Linux differences stay below 2e-6.
The default CPU bundle is complete and must be preserved. Next: repeatable HTTP session acceptance with token-free evidence.

Prepared: [repeatable HTTP session acceptance](docs/http-session-replay.md) in notebook 50.
The bounded client checks ordered synthetic events against the matching retained CPU service.
Saved evidence excludes ownership tokens. The model stays fixed, and the final test stays reserved.

Verified: [HTTP replay preflight](docs/experiments/http-session-replay-2026-12-08/README.md) completes all seventy-six synthetic events against the retained CPU image.
Two predictions, one skip, and a clean finish pass the response contract. Ownership tokens are not persisted.

Reviewed: [notebook-50 operator acceptance](docs/experiments/http-session-replay-2026-12-09/README.md) matches the synthetic preflight exactly.
The later `output_exists` rerun preserved that completed evidence. Next: offline verification and explicit cached-report reuse.

Prepared: [offline HTTP evidence and safe reuse](docs/http-replay-evidence.md) in notebook 51.
Notebook 50 distinguishes a new session from verified cached evidence before any HTTP submission.
The strict CLI preserves existing outputs. No model or final-test changes are part of this milestone.

Verified: [offline evidence and notebook reuse](docs/experiments/http-evidence-verification-2026-12-09/README.md) passes against the completed operator session.
The new notebook gate reuses that evidence without HTTP requests, model restoration, or evidence changes.

Reviewed: [notebook-51 operator verification](docs/experiments/http-evidence-operator-2026-12-09/README.md) passes offline inspection and returns `reuse`.
Saved evidence stays unchanged. Next: live session lifecycle safety checks with bounded synthetic probes.

Prepared: [HTTP session lifecycle safety](docs/http-lifecycle-audit.md) in notebook 52.
Twelve bounded requests check ownership, rejected sequences, explicit cancellation, and a fresh zero-duration session.
No sensor events, prediction epochs, model changes, or final-test observations are part of the live audit.

Verified: [synthetic lifecycle checks](docs/experiments/http-lifecycle-synthetic-2026-12-09/README.md) pass against the actual in-process CPU API routes.
The operator Docker audit remains opt-in. The model and final test remain unchanged.

Reviewed: [notebook-52 operator lifecycle audit](docs/experiments/http-lifecycle-operator-2026-12-10/README.md) passes eleven cases across twelve requests.
Next: one offline acceptance report combining the saved bundle, replay, and lifecycle evidence.

Prepared: [saved service acceptance report](docs/service-acceptance-report.md) in notebook 53.
One offline page combines validated bundle, replay, and lifecycle evidence with source hashes and interpretation limits.
Report generation needs no running service, model restoration, training, or GPU. The final test stays reserved.

Verified: [offline acceptance preflight](docs/experiments/service-acceptance-2026-12-10/README.md) combines the operator reports without changing source evidence.
The standalone page is a saved-evidence view. It adds no live readiness or model accuracy claim.

Reviewed: [notebook-53 operator publication](docs/experiments/service-acceptance-operator-2026-12-11/README.md) matches the earlier JSON and HTML preflight exactly.
The saved-evidence page passes offline verification. Next: a bounded idle-expiry audit with a dedicated short-timeout CPU service.

Prepared: [bounded idle-expiry audit](docs/http-idle-expiry-audit.md) in notebook 54.
A dedicated three-second CPU profile checks rejected-request nonrefresh, expiry, and fresh-session recovery in seven requests.
The ordinary service profile, model, and final test remain unchanged. Live execution stays opt-in.

Verified: [synthetic idle-expiry checks](docs/experiments/http-idle-synthetic-2026-12-11/README.md) pass actual API routes with a virtual clock and reject an injected refresh bug.
The operator audit remains opt-in against a dedicated short-timeout CPU service.

Reviewed: [notebook-54 operator expiry observations](docs/experiments/http-idle-operator-2026-12-11/README.md) records six passed cases, but lacks the final old-owner response timestamp.
A delayed-request control exposes a false-pass risk. Next: bound that response and repeat with version-1.1 evidence.

Prepared: [decisive idle-response window](docs/http-idle-response-window.md) in notebook 55.
The observer bounds the final old-owner exchange and refuses to infer missing timestamps from legacy reports.
A fresh version-1.1 audit preserves the original observations, fixed model, and reserved final test.

Verified: [decisive response-window regression](docs/experiments/http-idle-response-window-2026-12-11/README.md) rejects the old late-request false pass and preserves timely expiry checks.
The operator version-1.1 rerun remains opt-in in notebook 55.

Reviewed: [notebook-55 operator response window](docs/experiments/http-idle-response-operator-2026-12-14/README.md) passes with about half a second before the decisive cutoff.
Next: include validated idle evidence in an optional acceptance-report extension while preserving the original page.

Prepared: [acceptance page with complete idle evidence](docs/acceptance-idle-evidence.md) in notebook 56.
The optional idle configuration adds strict evidence validation and timing while preserving the original JSON and HTML.
Next larger milestone: define bounded response-loss recovery before implementing any automatic retry.

Verified: [offline acceptance with complete idle evidence](docs/experiments/acceptance-idle-2026-12-14/README.md) passes with unchanged original JSON and HTML.
The preview combines saved reports without live requests, model restoration, training, GPU use, or final-test observations.

Reviewed: [notebook-56 operator publication](docs/experiments/acceptance-idle-operator-2026-12-15/README.md) matches the offline preflight JSON and HTML exactly.
Next: specify response-loss recovery and test controlled request and response loss before implementing a retry cache.

Prepared: [response-loss recovery contract and fault controls](docs/response-loss-recovery.md).
The synthetic tests distinguish nondispatch from acceptance with a lost reply through the actual API routes.
The proposed optional receipt covers the latest owned event. Lost start and cancellation replies remain outside that guarantee.
The current service keeps its duplicate-rejection behavior; no retry or cache is enabled yet.

Verified: [response-loss fault controls](docs/experiments/response-loss-contract-2026-12-15/README.md) pass 22 focused tests within the 937-test synthetic CI selection.
These observations establish the current failure boundaries. The proposed recovery cache and client retries remain unimplemented.

Prepared: [optional server receipts](docs/server-receipts.md) provide exact successful owned replies after explicit header negotiation.
The synthetic checks cover storage bounds, expiry, terminal finish, failure cleanup, and concurrent request ordering.
Existing clients remain unchanged. Next: implement bounded client recovery before a matching-runtime frozen CPU operator audit.

Verified: [optional server receipt checks](docs/experiments/server-receipts-2026-12-15/README.md) pass 80 new tests within the 1,017-test synthetic CI selection.
Actual random-weight CPU predictions replay without extra runner calls. Existing clients, the fixed model, and the final test remain unchanged.

Prepared: [bounded client recovery](docs/bounded-client-recovery.md) adds an opt-in client with one exact-byte retry and local record deduplication.
Existing replay clients, YAML files, and reports keep their current behavior.
Next: prepare a frozen CPU operator audit with matching source-runtime packaging and explicit recovery evidence.

Verified: [bounded client recovery checks](docs/experiments/client-recovery-2026-12-15/README.md) pass 112 new tests within the 1,129-test synthetic CI selection.
Nine synthetic CPU fault cases recover exact replies without duplicate records or extra runner calls. The frozen-model operator audit remains separate.

Prepared: [frozen CPU recovery audit](docs/frozen-cpu-recovery-audit.md) in notebook 60.
The operator can verify the matching package, start the dedicated CPU service, and run a healthy control and one lost-reply case.
Synthetic CPU tests validate the observer through the actual API.

Reviewed: [notebook-60 operator recovery audit](docs/experiments/cpu-recovery-operator-2026-12-16/README.md) passes with one exact retry and identical ordered records.
The saved run retains the matching CPU package identity and fixed checkpoint.

[Offline acceptance with recovery evidence](docs/acceptance-recovery-evidence.md) adds the verified notebook-60 result and its audited CPU runtime.

[Offline acceptance handoff](docs/offline-acceptance-handoff.md) exports verified JSON and HTML with a checksum manifest.
A clean checkout can verify the package with standard Python.

[Single-file acceptance handoff](docs/offline-acceptance-handoff.md#pack-a-single-file) packages the verified report as a reproducible ZIP.
The same offline verifier checks the ZIP directly.

[Direct ZIP export](docs/offline-acceptance-handoff.md#export-a-zip-in-one-command) verifies and packages the saved acceptance evidence in one command.

[CPU acceptance release record](docs/experiments/offline-acceptance-release/README.md) pins the reviewed ZIP and lists the producer and reviewer checks.

[Development participant sensitivity](docs/experiments/development-participant-sensitivity/README.md) measures how the fixed recipe’s saved scores change when each participant is omitted.

[Deep and REM development errors](docs/experiments/development-deep-rem-errors/README.md) compare pooled and equal-participant confusion on the fixed recipe.
