# Docker, Apple Silicon, and MPS inference

Research date: 2026-11-27; source refresh: 2026-12-07. Scope: the fixed PyTorch sleep classifier on an M4 Pro Mac and a Linux CPU container.
This review used official documentation and project source code. It installed no runtimes and ran no GPU operations or model inference.

## Finding

“Docker cannot use the Mac GPU” is too broad.
Stock Docker Desktop does not document ordinary Linux-container MPS passthrough, but Docker-related Metal inference and third-party bridges exist.
The current CPU image does not acquire those capabilities by changing its device argument.

For this project, retain two explicit paths:

1. Validate the frozen CPU bundle for ordinary Docker inference.
2. Keep native macOS MPS testing available as a separate, operator-controlled path.

A containerized frontend can call the native MPS service. A later experiment can assess a third-party operator bridge.
Neither architecture requires training. Both require separate transport and numerical parity checks.
These are project recommendations, not results from GPU execution during this review.

## What the platform names mean

| Path | Where GPU operators execute | Fit for the current custom PyTorch model |
| --- | --- | --- |
| Native macOS PyTorch MPS | Native Mac process | Existing direct execution path; requires a compatible MPS bundle |
| Ordinary Docker Desktop Linux container | No documented native MPS device | Use a validated CPU bundle |
| Current OrbStack Linux container | No documented native MPS backend in the reviewed product material | Use CPU, or call a separate native service |
| Container client plus native FastAPI worker | Native Mac process reached over HTTP | Preserves model implementation; adds a service boundary |
| Docker Model Runner | Native Metal-capable engine on Apple Silicon | Documented model engines do not directly load this custom sleep-model checkpoint |
| Lighter plus `lighter-mps` | Native host PyTorch, reached through an operator bridge | Relevant experimental candidate; exact model and PyTorch profile remain untested |
| Podman/libkrun Vulkan path | Guest Vulkan translated to host Metal | GPU acceleration exists, but this does not provide stock PyTorch MPS |
| `container-toolkit-mlx` | Native host MLX daemon | Current source loads language-model containers, not arbitrary PyTorch state |

The following sections provide the evidence and limits behind these classifications.

## Standard Docker Desktop and OrbStack

Docker Desktop runs its engine in a Linux VM. Its ordinary `--gpus` documentation restricts Linux-container GPU passthrough to Windows/WSL2.
The same page explicitly distinguishes other acceleration, including Docker Model Runner on other platforms.
Thus, that restriction is not evidence against every Docker-related Mac GPU solution.
[Docker VM architecture](https://docs.docker.com/desktop/features/networking/) · [Docker GPU support](https://docs.docker.com/desktop/features/gpu/)

OrbStack documents an unmodified Docker engine and Linux images. Its GPU-container feature request remains open in the reviewed issue tracker.
The issue is a request, not a supported implementation or an authoritative proof of impossibility.
No native MPS backend was documented in the reviewed OrbStack product pages.
This supports treating our existing OrbStack image as CPU-only; it does not rule out an external bridge.
[OrbStack engine description](https://docs.orbstack.dev/faq#can-i-use-the-same-docker-tools) · [Linux image support](https://docs.orbstack.dev/docker/) · [GPU request #1818](https://github.com/orbstack/orbstack/issues/1818)

PyTorch 2.15 documents MPS as a macOS Metal backend. Its availability example checks both the build and a compatible macOS/device environment.
It names macOS 15.0+ in that example. A Linux CPU wheel does not become a native macOS Metal build through a volume mount.
[Version-matched PyTorch MPS documentation](https://docs.pytorch.org/docs/2.15/notes/mps.html)

## Native MPS worker behind a container client

Docker documents `host.docker.internal` for reaching host services. OrbStack documents the same name and its host-network mode.
This makes the following architecture feasible without replacing our PyTorch model:

```text
container client or gateway
  -> HTTP session requests
  -> native macOS FastAPI process
  -> saved preprocessing and fixed PyTorch MPS model
```

The GPU work remains on macOS. The container does not receive a native MPS device.
[Docker host connection](https://docs.docker.com/desktop/troubleshoot-and-support/faqs/general/#how-do-i-connect-from-a-container-to-a-service-on-the-host) · [OrbStack host connection](https://docs.orbstack.dev/docker/network#connecting-to-servers-on-mac)

This is a suitable later integration option because our application already exposes the required session API.
The gateway must preserve owner tokens, event sequence numbers, and the single-worker state boundary.
It must not retry a successful mutation whose response was lost. Health must reflect backend readiness, not just gateway liveness.
Those requirements follow from our current [service contract](../local-service-and-ci.md), rather than from the container runtime.

Host binding needs runtime-specific verification. Container-local `127.0.0.1` is not generally the Mac's loopback address.
A host listener must be reachable from the selected VM network without unintentionally becoming a public listener.
No host-binding or firewall settings were changed during this review.
[Docker host-service guidance](https://docs.docker.com/ai/docker-agent/providers/nativ/#troubleshooting)

## Docker Model Runner is a real Metal exception

Docker's Model Runner documentation supports Metal acceleration on Apple Silicon for its native inference stack.
Its documented engines use model families and formats such as llama.cpp/GGUF, vLLM/Hugging Face, and Diffusers/DDUF.
The service is not a general replacement for `torch.load` and our Python model factory.
[Model Runner overview](https://docs.docker.com/ai/model-runner/) · [Engine and format documentation](https://docs.docker.com/ai/model-runner/inference-engines/)

There is a documentation inconsistency worth preserving.
The engine page still describes ordinary vLLM as Linux-only, while Docker's 4.62 release notes announce vLLM Metal for Mac.
Docker's current source includes a native macOS-arm64 vLLM-Metal installation directory and bundled Python runtime.
Therefore, the Linux-only engine table must not be used to claim that Docker lacks all Mac Metal inference.
[Docker release notes](https://docs.docker.com/desktop/release-notes/) · [Model Runner build source](https://github.com/docker/model-runner/blob/main/Makefile)

Upstream vLLM-Metal also documents an experimental PyTorch MPS backend for supported text-decoder families.
Its model matrix does not establish support for our small patch-transformer sleep classifier or GRU.
Changing a checkpoint's file format would not supply the missing model adapter and input semantics.
[Supported architectures](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md) · [Current backend boundaries](https://github.com/vllm-project/vllm-metal/releases)

## Lighter is the closest source-backed PyTorch bridge candidate

Lighter is a Docker-compatible runtime built on Apple's Hypervisor framework. Its README requires Apple Silicon and macOS 15+.
The reviewed release is v0.13.11, dated 2026-11-19, at commit `5387bb9b63bf97ab1b5a93863a1678759a673c03`.
The project uses MIT/Apache-2.0 licensing. An M4 Pro meets its stated chip family requirement; exact project compatibility remains untested.
[Project and requirements](https://github.com/fieldwork-ai/lighter) · [Release history](https://github.com/fieldwork-ai/lighter/releases)

The `lighter.sh/mps` device exposes a bridge to a native host Python process with MPS-enabled PyTorch.
Guest tensors hold remote handles, and eager operators cross the boundary through requests to that host process.
Host and guest PyTorch major/minor versions must match. This is operator remoting, not physical GPU passthrough.
[Acceleration design](https://github.com/fieldwork-ai/lighter/blob/main/docs/gpu.md)

Static source inspection confirms the key mechanism:

- The guest C++ extension registers an MPS dispatch implementation and boxed fallback. Unsupported argument types can raise errors.
- The host Python server resolves ATen operators and executes them using its native device.
- The package import registers that extension, then replaces the cached MPS-availability answer when necessary.

These findings verify an implemented mechanism, not successful execution of our model.
[Guest dispatch implementation](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/guest/torch-mps/csrc/lighter_mps.cpp) · [Host executor](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/guest/torch-mps/host/lighter_mps_host.py) · [Package initialization](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/guest/torch-mps/lighter_mps/__init__.py)

The reviewed build script defaults to PyTorch 2.14.0 and builds wheels for Python 3.11, 3.12, and 3.13.
Its gate defaults to Python 3.12 and exercises an MLP and convolution, including training operations.
Those upstream tests were read only; they were not run here.
They do not validate our Python-3.11/PyTorch-2.15 profile, attention operators, causal masks, streaming resets, or output probabilities.
[Wheel build profile](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/guest/torch-mps/build.sh) · [Gate configuration](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/scripts/gates/m11-mps.sh) · [Gate model fixture](https://github.com/fieldwork-ai/lighter/blob/5387bb9b63bf97ab1b5a93863a1678759a673c03/scripts/gates/fixtures/mps-client.py)

A later Lighter experiment would need a separate runtime profile and pinned bridge extension.
Do not silently import it into the already validated native-MPS bundle profile.
Record host and guest versions, operator failures, state integrity, prediction differences, and per-epoch transport cost.
Its per-operator remoting may matter for our small model; upstream large-model throughput claims do not answer that question.
No claim about project speed or exact numerical parity is made here.

## Other approaches do not directly solve this model's MPS requirement

Podman/libkrun provides a real Vulkan-to-Metal path through virtio-gpu, Mesa Venus, virglrenderer, and MoltenVK.
Red Hat describes containerized llama.cpp using that stack. Krunkit requires macOS 14+ and has Apache-2.0 licensing.
That is useful GPU acceleration, but it does not itself implement stock PyTorch's `mps` backend.
[Red Hat implementation explanation](https://developers.redhat.com/articles/2025/06/05/how-we-improved-ai-inference-macos-podman-containers) · [Krunkit requirements](https://github.com/libkrun/krunkit)

Apple's `container` runs Linux workloads in lightweight VMs. The reviewed README requires Apple Silicon and macOS 26+.
Its request for a GPU runtime flag remains open.
Apple separately documents Metal graphics acceleration for macOS guests; that does not establish MPS compute support for a Linux guest.
A macOS VM could host a native worker, but it would be a separate VM deployment, not our Linux OCI image.
Its PyTorch compute path would still need validation.
[Apple container](https://github.com/apple/container/blob/main/README.md) · [GPU flag request](https://github.com/apple/container/issues/1511) · [Apple macOS guest graphics](https://developer.apple.com/documentation/paravirtualizedgraphics)

`container-toolkit-mlx` is another host-service bridge with an MIT license. Its Swift package targets macOS 15 and uses an MLX language-model factory.
Its server provides model-loading, generation, and embedding RPCs. The README labels it early development and requests more hardware coverage.
It does not expose our PyTorch checkpoint interface. Its stated macOS minimum also does not replace Apple's current container-runtime requirements.
[Swift package](https://github.com/RobotFlow-Labs/container-toolkit-mlx/blob/11d18c590b7f034ccb3ea7719bed57d1e3d1e241/Package.swift) · [Actual model loader](https://github.com/RobotFlow-Labs/container-toolkit-mlx/blob/11d18c590b7f034ccb3ea7719bed57d1e3d1e241/Sources/MLXContainerDaemon/ModelManager.swift) · [Server RPCs](https://github.com/RobotFlow-Labs/container-toolkit-mlx/blob/11d18c590b7f034ccb3ea7719bed57d1e3d1e241/Sources/MLXContainerDaemon/MLXInferenceServer.swift) · [Project scope](https://github.com/RobotFlow-Labs/container-toolkit-mlx)

Converting to MLX, Core ML, ExecuTorch, or a Vulkan model engine is another backend-porting project.
It would require its own operator, preprocessing, reset, and probability parity evidence. It is not CPU/MPS selection of the existing implementation.
ExecuTorch itself lists distinct Linux and macOS backends.
[ExecuTorch backend separation](https://docs.pytorch.org/executorch/1.2/desktop-backends.html)

## What was and was not verified

Verified by reading: current platform documentation, project requirements, release history, source-backed bridge mechanisms, and model-loading interfaces.
Public bridge source files were downloaded to a temporary folder for static inspection only.
No bridge package was imported. No runtime, daemon, virtual machine, model, driver, or external service was installed or started.
No GPU, training, final-test observation, or model benchmark was used.

Recommended order: complete fixed-model CPU validation for portable Docker serving; retain native MPS; then consider an explicit host-service or Lighter parity experiment.
The latter requires separate authorization for GPU execution. The current no-GPU instruction permits research and test preparation, not a claimed MPS result.


## Source refresh: 2026-12-07

The latest published Lighter release remains v0.13.11, published on 2026-11-19, according to the GitHub release API.
The version-specific source review above remains the release baseline; it is not a claim about every later development commit.
[Latest release metadata](https://api.github.com/repos/fieldwork-ai/lighter/releases/latest) · [Reviewed release](https://github.com/fieldwork-ai/lighter/releases/tag/v0.13.11)

Docker's current GPU page still distinguishes Windows/WSL2 `--gpus` passthrough from other GPU-accelerated inference products.
Its Model Runner overview still documents Apple Silicon support and model-specific engines, rather than a general custom-checkpoint loader.
[GPU scope](https://docs.docker.com/desktop/features/gpu/) · [Model Runner scope](https://docs.docker.com/ai/model-runner/)

No GPU runtime was installed or tested during this refresh. The project-specific MPS bridge remains an unexecuted compatibility experiment.
The separate CPU validation now passes in native CPU, isolated Linux replay, and Docker FastAPI prediction checks.
See [the measured CPU evidence](../experiments/cpu-bundle-validation-2026-11-27/README.md).
