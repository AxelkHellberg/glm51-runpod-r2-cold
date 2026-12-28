# glm51-runpod-r2-cold

Cost-aware infrastructure workflow for serving `zai-org/GLM-5.1-FP8` on Runpod with `vLLM`, using Cloudflare R2 as the only persistent artifact layer.

This project is intentionally narrow: it optimizes for near-zero idle compute cost, not for the fastest possible startup. The pod is created on demand, restores or downloads the model into its final path, serves an OpenAI-compatible API, and is then deleted completely.

## Why this exists

Large open-weight models are expensive to keep warm. This repository explores a pragmatic tradeoff:

- no always-on pod
- no Runpod network volume
- no serverless endpoint
- one cold artifact cache in R2
- one disposable pod per session

That design keeps idle cost effectively at zero, but it makes the first successful boot slow and operationally sensitive to GPU availability.

## What the repo demonstrates

- direct Runpod REST orchestration from Python with `httpx`
- disk-aware model bootstrap for a `~700 GiB` artifact footprint
- R2 manifest-based restore and mirror flow with `boto3`
- containerized `vLLM` serving based on the official `vllm/vllm-openai:glm51` image
- explicit safety rails for destructive actions and live cloud provisioning

## Serving shape

- Model: `zai-org/GLM-5.1-FP8`
- Served model name: `glm-5.1-fp8`
- Tensor parallel size: `8`
- Tool-call parser: `glm47`
- Reasoning parser: `glm45`
- Auto tool choice: enabled
- Default GPU target: `8x NVIDIA H200`

Anything other than `8x NVIDIA H200` should be treated as experimental.

## Cold-start flow

1. `make doctor` validates Runpod access, R2 access, image config, and cache state.
2. `make plan` prints the exact pod payload without provisioning anything.
3. `make live-up` creates a disposable Runpod pod only after an explicit gate.
4. The entrypoint restores the model from R2 if a manifest exists. Otherwise it downloads directly from Hugging Face into the final model path and optionally mirrors the artifacts back to R2.
5. `vLLM` serves on port `8000` using the OpenAI-compatible API.
6. `make live-down` destroys the pod completely.

## Runpod REST v2 compatibility

The client targets `https://api.runpod.io/v2`, following the official
[migration guide](https://docs.runpod.io/api-reference-v2/migrate-from-v1) and
[OpenAPI schema](https://github.com/runpod/docs/blob/f2816d8b9fcad61c2615fd9f1ad08001679da423/api-reference-v2/openapi.json).
REST v1 has been retired. Pod inventory follows every cursor page before reuse
or project cleanup; malformed or repeated pagination stops the command rather
than treating a partial inventory as complete. Pod status, cost and GPU metadata
use the v2 response fields. Start/stop use the v2 action endpoint.

`make plan` prints the native v2 create payload with secrets redacted. This
project supports one GPU type per request (`RUNPOD_GPU_TYPE_IDS` must contain
exactly one value), on-demand GPU compute, explicit ports, and the existing
COMMUNITY-to-SECURE capacity fallback. The v2 request uses `cloud`, `image`,
`disk`, `gpu` and optional `registry`. Removed v1 placement hints
`supportPublicIp`, `gpuTypePriority` and `dataCenterPriority` are not sent;
their legacy configuration fields do not control v2 placement. Use
`dataCenterIds` to constrain locations. Interruptible compute and non-null
`volume_in_gb` are rejected. No persistent, network or global mounts are sent:
R2 remains the only persistent artifact layer. The existing `LIVE_DEPLOY=1` and
`LIVE_ACTION_ACK=DONE` gate still applies.

`make live-down` and project cleanup terminate Pods directly with DELETE, which
releases compute and deletes the Pod. Only the documented empty `204` response
confirms teardown. Unexpected responses (including other success statuses),
HTTP errors and transport failures stop before local state is cleared. A `404`
can also mean inaccessible resources, so this migration retains local state on
that response. Investigate it before retrying; a timeout may have occurred after
the provider applied the deletion. Project cleanup also stops before deleting
R2 objects if any Pod deletion is unconfirmed. No mutation is retried
automatically after an ambiguous provider response.

The migration is validated offline with HTTPX MockTransport and temporary local
state through the operator commands. It has not been tested against a live v2
account, rented GPUs, model downloads or serving processes.

## Validation status

What has been validated in this repo:

- local environment install with `uv`
- Python package import and script compilation
- native v2 Runpod payload generation and secret redaction
- mocked Runpod v2 preflight, reuse, readiness and cleanup commands

Historical v1 live checks do not establish live v2 compatibility.

What is still operationally constrained:

- the official `8x H200` shape is expensive and can be hard to rent on demand
- the first successful cold boot without an R2 cache is slow because the model is very large
- this is not a benchmarked production deployment

## Known limitations

- This repository is model-specific rather than a generic deployment framework.
- Automated tests cover configuration, command-building and mocked v2 orchestration, not live cloud execution.
- Runpod capacity is an external dependency. Even correct requests can fail when the requested GPU shape is unavailable.
- For this model size, “low idle cost” does not mean “low runtime cost.” The design saves money when idle, not necessarily while the pod is running.

## Project structure

- `config/`: default settings and the `r2-cold` mode definition
- `docker/`: Docker build and container entrypoint
- `scripts/`: operator-facing commands
- `src/glm51_runpod_r2_cold/`: shared config, Runpod API, R2, bootstrap, and state logic
- `tests/`: fast unit tests for config and serving-shape logic

## Environment

Copy `.env.example` to `.env` and fill the required values:

```bash
cp .env.example .env
```

The repository expects at least:

- `RUNPOD_API_KEY`
- `RUNPOD_IMAGE_NAME`
- `R2_ACCOUNT_ID`
- `R2_BUCKET`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`

Optional values:

- `RUNPOD_CONTAINER_REGISTRY_AUTH_ID` for private registry pulls
- `HF_TOKEN` for gated or rate-limited Hugging Face downloads

## Quickstart

```bash
make sync
make test
make doctor
make plan
```

For a real deployment:

```bash
make build IMAGE_NAME="$RUNPOD_IMAGE_NAME"
# push the image to your registry
# set LIVE_DEPLOY=1 in .env
make live-up
make live-up LIVE_ACTION_ACK=DONE
make live-test PROMPT="Explain WireGuard vs OpenVPN in modern production terms"
make live-down
```

## Commands

- `make sync`: install the local Python environment with `uv`
- `make test`: run the fast unit test suite
- `make doctor`: validate env, Runpod access, and R2 access
- `make build IMAGE_NAME=...`: build the Docker image locally
- `make plan`: print the exact Runpod pod payload
- `make live-up`: create or reuse the project pod after the live-action gate
- `make live-test PROMPT="..."`: send a prompt to the live OpenAI-compatible endpoint
- `make live-down`: destroy the tracked pod
- `make nuke-project CONFIRM=glm51-runpod-r2-cold`: delete only project-owned pods, mirrored R2 objects, and local state

## Safety

- No Runpod templates are created or used.
- No Runpod network volumes are created or used.
- Cleanup targets only pod names that match the project prefix.
- Local runtime state lives under `.state/` and is not committed.
- The R2 manifest is written after uploads complete, so partial mirrors are not exposed as valid caches.

## Portfolio note

This is best read as an AI infra / LLMOps project, not as an end-user app. It shows system design, cost tradeoff thinking, cloud automation, and operational safety around large-model inference.
