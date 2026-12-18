# Project roadmap

Updated on 2026-11-13. Each milestone uses a separate reviewed work chunk.
Training remains operator-controlled. Keep final test participants reserved until model choices are fixed.

## Completed foundation

- Audit the cohort and freeze participant splits
- Prepare causal features with explicit coverage rules
- Measure majority, logistic-regression, and class-weighted references
- Train the first GRU and compare five controlled settings on MPS
- Verify OPAL's offline keep wrapper with synthetic inputs
- Replicate the GRU patience comparison across three seeds
- Complete a live Codex-powered OPAL pilot with one applied optimizer change
- Complete five-fold grouped development validation for the fixed GRU recipe
- Complete the matched five-fold causal Transformer comparison
- Complete the width-32 capacity test; retain width 16 as the development reference
- Complete the width-16 budget test; measure REM gains with forty epochs and patience twelve
- Replicate paired budget gains across seeds 42, 43, and 44
- Complete the seed-42 context-thirty comparison; measure Wake/Deep gains and a REM trade-off
- Replicate context-thirty gains across three seeds and adopt it as the working development reference
- Complete seed-42 dropout 0.1 versus 0.2; measure a modest macro-F1 gain and lower selected-checkpoint NLL
- Replicate dropout 0.2 across three seeds; measure small mean macro-F1 and NLL gains with mixed class trade-offs

The [shared-seed results](experiments/gru-seeds-2026-11-04/README.md) and
[successful OPAL retry](experiments/opal-retry-2026-11-05/README.md) record the current findings.
OPAL remains optional. Conventional Adam is the next reference.

## Next experiment milestone

Completed: the two-fold diagnostic repeat reproduced original histories and selected checkpoints exactly.
Its fixed-weight training/validation curves and matched persistent errors support probability overfitting.
See the [measured diagnostic results](experiments/transformer-diagnostics-2026-11-12/README.md).

Completed: constant 0.0003 improves selected NLL but loses mean macro-F1 and REM/Deep recall on the two diagnostic folds.
Retain the measured constant-0.001 stage-classification reference.
See the [learning-rate results](experiments/transformer-learning-rate-2026-11-12/README.md).

Completed: plateau scheduling improves NLL and within-run smoothness but loses mean macro-F1 and REM/Deep recall.
Retain the constant-0.001 reference. Stop the local optimizer grid.
See the [measured scheduler results](experiments/transformer-plateau-2026-11-12/README.md).

Completed: the seed-42 patch architecture gains mean fold macro-F1, pooled NLL, and REM precision/recall/F1.
Four of five folds and fourteen of 26 participants improve macro-F1. Cold-start performance remains a concern.
See the [measured patch comparison](experiments/causal-patch-transformer-2026-11-13/README.md).

Completed: patch-size-three gains repeat across all three seeds. Mean paired macro-F1 gain is 0.01201.
Use it as the working development reference while retaining stage, transition, and short-history caveats.
See the [measured patch replication](experiments/patch-transformer-seeds-2026-11-13/README.md).

Completed: [patch size two versus three](experiments/patch-size-comparison-2026-11-13/README.md) loses mean fold macro-F1 by 0.00773.
Only one of five folds improves. REM F1 rises through recall, while Deep F1 and selected pooled NLL worsen.
Retain patch size three. Short-history gains do not establish a general transition benefit.

Completed: [AdamW decay 0.01](experiments/patch-adamw-2026-11-16/README.md) gains only 0.00075 mean fold macro-F1.
Only folds 04 and 05 improve. Selected NLL gains include material checkpoint-selection effects.
Retain the original Adam, patch-size-three recipe as the working reference.

Completed: [training-only label smoothing 0.05](experiments/patch-label-smoothing-2026-11-16/README.md) loses mean fold macro-F1 by 0.00130.
Accuracy rises by 0.185 percentage points, mainly through Light. Deep and REM F1 decline; late probability overfitting remains.
Retain the original unsmoothed Adam/P3 reference and stop the local optimizer/loss grid for now.

Completed: the [causal feature audit and offline evaluation view](causal-feature-audit.md) align four saved recipes on 22,708 development targets.
The [measured snapshot](experiments/causal-feature-audit-2026-11-17/README.md) identifies 3,086 persistent Deep/REM-to-Light errors and a sampling-cadence caveat.
No model training or final-test observation reads occurred. Diagnostic features remain outside the training schema.

Prepared: [window-local heart-rate deviation and availability](window-local-heart-rate.md) in notebook 29.
Reuse the original five-fold Adam/P3 reference. Keep the thirty-epoch raw information boundary and all eligible targets.
Completed: [seed-42 HR feature results](experiments/window-local-heart-rate-2026-11-17/README.md) improve mean fold macro-F1 by 0.01316.
REM improves, but Wake F1, Deep recall, and transition scores decline.
Prepared: [HR feature seed replication](window-local-hr-seeds.md) in notebook 30.
Reuse all references and candidate seed 42. Timo runs the ten new candidate fits locally.
Completed: [HR seed replication](experiments/window-local-hr-seeds-2026-11-18/README.md) gains mean fold macro-F1 at all three seeds.
The mean paired seed effect is +0.01834; Wake F1 declines at every seed.
Prepared: [availability-only control](hr-availability-control.md) in notebook 31.
Reuse the full-HR seed-42 result. Timo trains five masked candidates, capped at 200 total epochs.
The deviation channel becomes zero; availability, model shape, initialization layout, and other controls stay fixed.
Resolve sampling semantics before adding motion-change features. Preserve eligibility and fit transforms on training participants only.
Extend the local viewer through separate run/epoch navigation and evidence-bookmark milestones.
The final-test participants remain reserved.

## Model and evaluation milestones

- Check participant sensitivity with grouped development folds
- Compare causal feature additions and context lengths
- Compare a small causal Transformer after establishing a reproducible GRU reference
- Assess Mamba only after checking runtime support and the experiment's purpose
- Evaluate the reserved test set once model choices are fixed

## Later engineering milestones

These items are roadmap work, outside the next experiment milestone.

| Milestone | Scope | Readiness condition |
| --- | --- | --- |
| Local evaluation workspace | Initial offline participant/recipe/feature viewer delivered; extend run and epoch navigation plus evidence bookmarks | Reuse validated artifact contracts and keep training behind explicit commands |
| Portable inference | Load a versioned checkpoint, scaler, feature schema, and causal history | Model recipe and prediction contract are defined |
| FastAPI service | Validate timestamps, coverage, and session boundaries; return probabilities, labels, and model version | Offline and streaming predictions agree on the same completed epochs |
| Docker | Build a locked CPU training/inference environment; mount data and artifacts externally | Script and inference interfaces are stable |
| Economical CI | Run lint, unit tests, and synthetic inference checks; cache dependencies and avoid duplicate branch/PR jobs | Check commands and dependency groups are stable |
| Delivery pipeline | Build and publish versioned images; use a manual deployment gate | A deployment target and release policy exist |

Keep model training and dataset downloads outside routine CI.
Use scheduled or manual jobs for longer validation when needed.
Native macOS execution remains the MPS path; Docker does not provide Apple's MPS accelerator.
Keep the first API aligned with the selected model's actual inputs.
Do not accept steps as a meaningful feature until a trained recipe uses them.
Specify warm-up and missing-data behavior before exposing session predictions.

The shared-seed milestone is prepared in [notebook 09](../notebooks/09_gru_seed_comparison.ipynb).
See its [fixed protocol](gru-seed-comparison.md) before launching the six runs.

The [seed results](experiments/gru-seeds-2026-11-04/README.md) are recorded.
The next [Codex-powered OPAL pilot](opal-pilot.md) is prepared in notebook 10 and remains operator-controlled.

Grouped development validation is completed and reproducible through [notebook 11](../notebooks/11_grouped_validation.ipynb).
Its [protocol](grouped-validation.md) and the [learning review](learning-review.md) separate observed results from hypotheses.

The causal Transformer comparison is completed in [notebook 12](../notebooks/12_transformer_comparison.ipynb).
See its [fixed protocol](transformer-experiment.md) before training.

Completed: [availability-only control](experiments/hr-availability-control-2026-11-18/README.md) loses macro-F1 and accuracy on all five folds.
Retain HR deviation. Next, test the flag’s contribution with a fixed-shape deviation-only control.

Prepared: [deviation-only control](hr-deviation-only.md) in notebook 32.
Test the flag’s conditional contribution while retaining the same model layout and full-HR reference.
Timo runs five fresh fits locally; no scores exist yet.

Completed: [deviation-only control](experiments/hr-deviation-only-2026-11-18/README.md) loses mean fold macro-F1 by 0.00577.
Keep availability for now. Next, replicate this unchanged mask with seeds 43 and 44, reusing the full-HR references.

Prepared: [deviation-only seed replication](hr-deviation-only-seeds.md) in notebook 33.
Test whether the smaller, mixed flag effect repeats before changing the working full-HR reference.
Timo trains the ten new candidates locally. The reserved final test stays untouched.

Completed: [flag replication](experiments/hr-deviation-only-seeds-2026-11-18/README.md) shows no consistent benefit from removal.
Keep both HR channels. Next, compare twenty versus ten past HR epochs within the same thirty-epoch input window.

Prepared: [twenty-epoch HR reference](hr-history-horizon.md) in notebook 34.
Keep both channels, the same thirty raw epochs, and 2,852 parameters. Only the reference horizon and resulting deviation normalization change.
Five candidate fits remain operator-controlled; the full-HR reference is reused.

Completed: [twenty-epoch HR comparison](experiments/hr-history-20-2026-11-19/README.md) does not improve the primary score.
Keep ten past epochs and both HR channels. Next, audit fixed-lag motion diagnostics, sampling support, and residual stage errors without training.

Completed: [fixed-lag motion audit](motion-grid-audit.md) in notebook 35.
Validate one-second axis changes, reading age, pair support, and residual stage errors before training with another feature.
The full-HR ten-epoch recipe and final-test reservation stay unchanged.

All 22,708 targets have grid-change estimates. Review the measured audit before one later motion-feature ablation.

Prepared: [fixed-lag motion ablation](fixed-lag-motion-ablation.md) in notebook 36.
Reuse the full-HR ten-epoch reference; add one sensor channel and keep all other settings fixed.
Five development folds are prepared. Timo controls training; no candidate performance is available yet.

Reviewed: [fixed-lag motion results](experiments/fixed-lag-motion-2026-11-20/README.md) improve mean fold macro-F1 by 0.00715, with CPU/MPS confounding.
Keep the full-HR reference. Recommend the same motion candidate on MPS before changing another setting.

Prepared: [MPS motion repeat](fixed-lag-motion-mps.md) in notebook 37.
Repeat the identical seed-42 motion recipe on explicit MPS against the measured MPS reference.
Preserve the CPU run and all other controls. Five new fits remain operator-controlled.

Reviewed: [MPS motion results](experiments/fixed-lag-motion-mps-2026-11-20/README.md) gain mean fold macro-F1 by 0.00680 at seed 42.
The fold effects are uneven, and selected NLL worsens. Recommend MPS seed-43/44 motion replication before another intervention.

Prepared: [MPS motion seed replication](motion-mps-seeds.md) in notebook 38.
Reuse all three references and seed-42 motion. Train only ten new seed-43/44 candidate folds on explicit MPS.
Keep all other settings fixed and the final test reserved. Training remains operator-controlled.

Reviewed: [MPS motion seed results](experiments/motion-mps-seeds-2026-11-20/README.md) improve primary macro-F1 at all three seeds.
Use motion as the working feature reference. Deep remains mixed, and partial-history performance declines.
Next: test a lower constant learning rate at seed 42, keeping the motion recipe and other controls fixed.

Prepared: [motion learning-rate comparison](motion-learning-rate.md) in notebook 39.
Compare 0.0003 with the completed seed-42 MPS motion reference at 0.001.
Keep the forty-epoch cap and all other controls fixed. Five new fits remain operator-controlled.

Reviewed: [lower-rate motion results](experiments/motion-learning-rate-2026-11-20/README.md) lose primary macro-F1 within forty epochs.
Keep LR0.001. Recommend a separate longer-budget test of LR0.0003 because three folds reach the cap.

Prepared: [motion training-budget follow-up](motion-training-budget.md) in notebook 40.
Permit eighty epochs at LR0.0003, retaining patience twelve and every other optimization setting.
Compare the first forty epochs with the full new trajectory. Original notebook-39 weights are unavailable locally.
Historical findings remain preserved. Five fresh fits remain operator-controlled; the final test stays reserved.

Reviewed: [eighty-epoch budget results](experiments/motion-training-budget-2026-11-23/README.md) partly close the lower-rate gap.
Mean fold macro-F1 gains 0.00459 against the prefix, but remains below LR0.001. No fold reaches eighty epochs.
Keep the working LR0.001 recipe. Next, audit chronological inference before another training sweep.

Prepared: [chronological inference audit](chronological-inference.md) in notebook 41.
Replay the frozen LR0.001 motion checkpoints one completed epoch at a time and compare offline probabilities.
The full audit remains opt-in. A bounded MPS preflight passed; no new model training is needed.
After parity, consolidate the model card and inference contract before another model sweep.

Reviewed: [chronological inference results](experiments/chronological-inference-2026-11-23/README.md) pass across all 22,708 development validation epochs.
The largest probability difference is 8.94e-7, with zero class disagreements and matched history/reset behavior.
Next, consolidate the model card and versioned inference-bundle contract, including measured limitations and compatibility requirements.
Follow with raw-sensor adapter parity before deployment components. No new training or final-test reads are needed for the next contract milestone.

Prepared: [research model card](model-card.md) and [inference-bundle contract v1](inference-bundle-contract.md).
Versioned schemas define evaluation-fold manifests and label-free epoch requests/responses.
The contract separates original training checkpoints from sanitized inference bytes and specifies compatibility, validation, and rollback.
Review this contract before implementing the evaluation-bundle exporter and loader.
No new training, final-test evaluation, or deployment artifact is included in this milestone.

Prepared: [evaluation-bundle exporter and loader](evaluation-bundles.md) in notebook 43.
The exporter verifies the completed chronological source, sanitizes inference fields, checks full-fold parity, and atomically publishes immutable files.
The loader verifies runtime identity, schemas, files, hashes, and fitted metadata before creating a stream.
Standard wheels include schemas and runtime identity for loading without Git or source artifacts.
Keep the final test reserved. Raw-sensor adapter parity and deployment fitting remain separate milestones.

Verified: [evaluation-bundle preflight](experiments/evaluation-bundle-preflight-2026-11-24/README.md) preserves all 4,587 selected-fold class predictions.
An isolated runtime wheel loads copied bundle files without the original artifact tree, data, source modules, or Git.
Keep default notebook-43 publication operator-controlled. Next, audit raw-sensor-to-epoch equivalence on development data.

Verified: [notebook-43 operator export and loading](experiments/evaluation-bundle-2026-11-24/README.md) preserves all 4,587 fold-01 predicted classes.
A matching-wheel check also preserves thirty-three synthetic responses with original inputs and Git blocked.
Metadata inspection remains available after later commits; actual loading retains the exact-runtime requirement.
Next: audit label-free raw-sensor preparation, including clock-based epochs, coverage, and history resets.
Offline eligibility currently uses scored-label availability. A live adapter must not use that ground-truth signal.
No new training or final-test evaluation is needed for this audit.

Verified: [label-free raw-sensor preparation audit](label-free-sensor-audit.md) in notebook 44.
Six base features and six coverage measurements match on all 23,823 shared development epochs.
Fixed-lag motion matches exactly on 22,705 saved identities; three eligible tail epochs remain outside the conservative clock boundary.
Keeping covered unscored epochs changes 566 shared model contexts across fifteen participants. No model was loaded or trained.
Next: replay the frozen models with sensor-only eligibility and resets, then score shared development targets after prediction.
Keep the final test reserved. Restore saved fitted transforms; do not infer reset boundaries from labels.

Prepared: [frozen-model sensor-only replay](sensor-only-replay.md) in notebook 45.
Keep the original five seed-42 MPS checkpoints and their saved fitted transforms.
Candidate selection and history resets use sensor fields only. Join scored targets after candidate prediction.
A fold-01 preflight reproduced all 4,587 legacy-control probabilities exactly without training.
Run the full five-fold replay locally to compare paired scores and disclose unscored predictions and tail exclusions.
The full-study output remains fresh, and the final test stays reserved.

Reviewed: [full sensor-only frozen replay](experiments/sensor-only-replay-2026-11-25/README.md) passes all five legacy controls with exact probability agreement.
On 22,705 shared targets, accuracy rises by 0.1277 percentage points and pooled macro-F1 by 0.003528. REM F1 falls slightly.
All 177 changed class decisions occur within the 566 changed histories. The other 22,139 shared probabilities remain identical.
No training ran, fitted state stayed unchanged, and the final test remained reserved.
Next: implement a bounded raw-event adapter with explicit clock, completion, session-end, and late-event rules.
Use chunking parity and frozen predictions to verify the adapter before deployment services or further model tuning.

Prepared: [bounded raw-event adapter and audit](raw-event-adapter.md) in notebook 46.
Per-stream watermarks close thirty-second epochs. Late events are rejected, exact duplicates are counted, and overflow raises without dropping data.
An explicit session end drains complete epochs and counts discarded tail events. Pending event queues have a fixed combined cap.
A thirty-epoch development preflight preserves batch features and frozen MPS predictions exactly for two chunk sizes.
The full twenty-six-participant audit remains opt-in. No model training or final-test observation reads are needed.

Reviewed: [full bounded raw-event adapter audit](experiments/raw-event-adapter-2026-11-26/README.md) passes for twenty-six development participants and two chunk sizes.
All 24,738 epochs match batch preparation, and all 23,674 canonical frozen predictions match notebook 45 exactly.
Queue peaks are 2,131 and 3,026 events under the 8,192 cap. Every session conserves accepted events and closes cleanly.
No model, fitted transform, or test-set observation changed. This adds input parity evidence, not new accuracy results.
Next: a versioned, single-session JSONL inference runner combining the verified adapter and evaluation bundle, before network serving.

Prepared: [single-session raw-event inference](raw-session-inference.md) in notebook 47.
A strict JSONL protocol connects the bounded adapter to the verified frozen evaluation bundle.
Synthetic inputs exercise prediction, coverage skips, explicit finish, and model integrity.
No training or final-test observations are part of this milestone.

Reviewed: [notebook-47 operator session](experiments/raw-session-2026-11-26/README.md) passes export and synthetic inference.
All 4,587 fold-01 class decisions match, and the matching wheel reproduces all five synthetic response records exactly.
The session emits two predictions, one coverage skip, and a clean finish with unchanged model state.
Next: economical synthetic CI, then a local FastAPI session interface with explicit lifecycle and resource limits.
Keep the model fixed and the final test reserved.

Prepared: [economical CI and local HTTP service](local-service-and-ci.md).
One CPU job checks lint, selected synthetic contracts, and exact-revision wheel contents. Docker health checks are manual.
A single-worker FastAPI interface adds session ownership, event sequencing, expiry, and cancellation around the unchanged runner.
The default container serves health checks without a bundle. Validated Linux CPU inference remains a separate milestone.
No datasets, training, or GPU inference are part of this work. Keep the final test reserved.

Prepared: [CPU bundle validation and Docker inference](cpu-bundle-validation.md).
The frozen CPU export compares full development-fold probabilities, classes, histories, and resets with saved MPS outputs.
A separate CPU manifest records measured parity and binds a label-free replay for Linux container checks.
MPS alternatives are documented in the [container research](research/docker-mps-2026-11-27.md).
Keep the model fixed, the final test untouched, and training and GPU execution disabled.

Verified: [frozen CPU and Docker inference](experiments/cpu-bundle-validation-2026-11-27/README.md).
Both native and Linux CPU preserve all 4,587 recorded MPS class decisions within the 2e-6 probability tolerance.
Docker FastAPI reports ready and completes the synthetic raw-event session with two predictions and one coverage skip.
No training, GPU execution, or final-test observation reads occurred.

Reviewed: [notebook-49 operator export and replay](experiments/cpu-bundle-validation-2026-12-07/README.md).
All 4,587 class decisions, histories, and resets match the saved reference. Native and Linux differences stay below 2e-6.
The default CPU bundle is complete and must be preserved. Next: repeatable HTTP session acceptance with token-free evidence.

Prepared: [repeatable HTTP session acceptance](http-session-replay.md) in notebook 50.
The bounded client checks ordered synthetic events against the matching retained CPU service.
Saved evidence excludes ownership tokens. The model stays fixed, and the final test stays reserved.

Verified: [HTTP replay preflight](experiments/http-session-replay-2026-12-08/README.md) completes all seventy-six synthetic events against the retained CPU image.
Two predictions, one skip, and a clean finish pass the response contract. Ownership tokens are not persisted.

Reviewed: [notebook-50 operator acceptance](experiments/http-session-replay-2026-12-09/README.md) matches the synthetic preflight exactly.
The later `output_exists` rerun preserved that completed evidence. Next: offline verification and explicit cached-report reuse.

Prepared: [offline HTTP evidence and safe reuse](http-replay-evidence.md) in notebook 51.
Notebook 50 distinguishes a new session from verified cached evidence before any HTTP submission.
The strict CLI preserves existing outputs. No model or final-test changes are part of this milestone.

Verified: [offline evidence and notebook reuse](experiments/http-evidence-verification-2026-12-09/README.md) passes against the completed operator session.
The new notebook gate reuses that evidence without HTTP requests, model restoration, or evidence changes.

Reviewed: [notebook-51 operator verification](experiments/http-evidence-operator-2026-12-09/README.md) passes offline inspection and returns `reuse`.
Saved evidence stays unchanged. Next: live session lifecycle safety checks with bounded synthetic probes.

Prepared: [HTTP session lifecycle safety](http-lifecycle-audit.md) in notebook 52.
Twelve bounded requests check ownership, rejected sequences, explicit cancellation, and a fresh zero-duration session.
No sensor events, prediction epochs, model changes, or final-test observations are part of the live audit.

Verified: [synthetic lifecycle checks](experiments/http-lifecycle-synthetic-2026-12-09/README.md) pass against the actual in-process CPU API routes.
The operator Docker audit remains opt-in. The model and final test remain unchanged.

Reviewed: [notebook-52 operator lifecycle audit](experiments/http-lifecycle-operator-2026-12-10/README.md) passes eleven cases across twelve requests.
Next: one offline acceptance report combining the saved bundle, replay, and lifecycle evidence.

Prepared: [saved service acceptance report](service-acceptance-report.md) in notebook 53.
One offline page combines validated bundle, replay, and lifecycle evidence with source hashes and interpretation limits.
Report generation needs no running service, model restoration, training, or GPU. The final test stays reserved.

Verified: [offline acceptance preflight](experiments/service-acceptance-2026-12-10/README.md) combines the operator reports without changing source evidence.
The standalone page is a saved-evidence view. It adds no live readiness or model accuracy claim.

Reviewed: [notebook-53 operator publication](experiments/service-acceptance-operator-2026-12-11/README.md) matches the earlier JSON and HTML preflight exactly.
The saved-evidence page passes offline verification. Next: a bounded idle-expiry audit with a dedicated short-timeout CPU service.

Prepared: [bounded idle-expiry audit](http-idle-expiry-audit.md) in notebook 54.
A dedicated three-second CPU profile checks rejected-request nonrefresh, expiry, and fresh-session recovery in seven requests.
The ordinary service profile, model, and final test remain unchanged. Live execution stays opt-in.

Verified: [synthetic idle-expiry checks](experiments/http-idle-synthetic-2026-12-11/README.md) pass actual API routes with a virtual clock and reject an injected refresh bug.
The operator audit remains opt-in against a dedicated short-timeout CPU service.

Reviewed: [notebook-54 operator expiry observations](experiments/http-idle-operator-2026-12-11/README.md) records six passed cases, but lacks the final old-owner response timestamp.
A delayed-request control exposes a false-pass risk. Next: bound that response and repeat with version-1.1 evidence.

Prepared: [decisive idle-response window](http-idle-response-window.md) in notebook 55.
The observer bounds the final old-owner exchange and refuses to infer missing timestamps from legacy reports.
A fresh version-1.1 audit preserves the original observations, fixed model, and reserved final test.

Verified: [decisive response-window regression](experiments/http-idle-response-window-2026-12-11/README.md) rejects the old late-request false pass and preserves timely expiry checks.
The operator version-1.1 rerun remains opt-in in notebook 55.

Reviewed: [notebook-55 operator response window](experiments/http-idle-response-operator-2026-12-14/README.md) passes with about half a second before the decisive cutoff.
Next: include validated idle evidence in an optional acceptance-report extension while preserving the original page.

Prepared: [acceptance page with complete idle evidence](acceptance-idle-evidence.md) in notebook 56.
The optional idle configuration adds strict evidence validation and timing while preserving the original JSON and HTML.
Next larger milestone: define bounded response-loss recovery before implementing any automatic retry.

Verified: [offline acceptance with complete idle evidence](experiments/acceptance-idle-2026-12-14/README.md) passes with unchanged original JSON and HTML.
The preview combines saved reports without live requests, model restoration, training, GPU use, or final-test observations.

Reviewed: [notebook-56 operator publication](experiments/acceptance-idle-operator-2026-12-15/README.md) matches the offline preflight JSON and HTML exactly.
Next: specify response-loss recovery and test controlled request and response loss before implementing a retry cache.

Prepared: [response-loss recovery contract and fault controls](response-loss-recovery.md).
Current-behavior tests expose accepted-reply loss without a model, live server, or external network.
Next: implement the optional server receipt and its resource bounds. Keep clients unchanged until that behavior passes synthetic checks.
Afterward, add the bounded client retry and a matching-runtime CPU operator audit.

Verified: [response-loss fault controls](experiments/response-loss-contract-2026-12-15/README.md) pass 22 focused tests within the 937-test synthetic CI selection.
These observations establish the current failure boundaries. The proposed recovery cache and client retries remain unimplemented.

Prepared: [optional server receipts](server-receipts.md) implement the reviewed server contract without changing clients.
Exact owned retries reuse saved bytes. Legacy duplicate rejection, fixed model policy, and the final-test reservation remain unchanged.
Next: add one bounded client retry with negotiation checks, exact-byte retention, and deduplication before an operator CPU audit.

Verified: [optional server receipt checks](experiments/server-receipts-2026-12-15/README.md) pass 80 new tests within the 1,017-test synthetic CI selection.
Actual random-weight CPU predictions replay without extra runner calls. Existing clients, the fixed model, and the final test remain unchanged.

Prepared: [bounded client recovery](bounded-client-recovery.md) implements explicit negotiation, one exact-byte retry, and local deduplication.
The client stops on unresolved outcomes without speculative cleanup. Existing replay and audit clients remain unchanged.
Next: prepare a separate frozen CPU operator audit with matching source-runtime packaging, fresh evidence paths, and recovery counters.

Verified: [bounded client recovery checks](experiments/client-recovery-2026-12-15/README.md) pass 112 new tests within the 1,129-test synthetic CI selection.
Nine synthetic CPU fault cases recover exact replies without duplicate records or extra runner calls. The frozen-model operator audit remains separate.

Prepared: [frozen CPU recovery audit](frozen-cpu-recovery-audit.md) in notebook 60.
The operator can verify the matching package, start the dedicated CPU service, and run a healthy control and one lost-reply case.
Synthetic CPU tests validate the observer through the actual API.

Reviewed: [notebook-60 operator recovery audit](experiments/cpu-recovery-operator-2026-12-16/README.md) passes with one exact retry and identical ordered records.
The saved run retains the matching CPU package identity and fixed checkpoint.

[Offline acceptance with recovery evidence](acceptance-recovery-evidence.md) adds the verified notebook-60 result and its audited CPU runtime.

[Offline acceptance handoff](offline-acceptance-handoff.md) exports verified JSON and HTML with a checksum manifest.
A clean checkout can verify the package with standard Python.

[Single-file acceptance handoff](offline-acceptance-handoff.md#pack-a-single-file) packages the verified report as a reproducible ZIP.
The same offline verifier checks the ZIP directly.

[Direct ZIP export](offline-acceptance-handoff.md#export-a-zip-in-one-command) verifies and packages the saved acceptance evidence in one command.

[CPU acceptance release record](experiments/offline-acceptance-release/README.md) pins the reviewed ZIP and lists the producer and reviewer checks.

[Development participant sensitivity](experiments/development-participant-sensitivity/README.md) measures how the fixed recipe’s saved scores change when each participant is omitted.

[Deep and REM development errors](experiments/development-deep-rem-errors/README.md) compare pooled and equal-participant confusion on the fixed recipe.

The [offline reviewer demo](demo/README.md) brings together the saved development results and CPU recovery audit.

The [deployment and API readiness review](deployment-readiness.md) closes the controlled CPU evaluation handoff.
A wider deployment requires an agreed target, client, and operational acceptance criteria.
