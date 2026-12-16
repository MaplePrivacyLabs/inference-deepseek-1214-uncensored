# `inference-deepseek-1214-uncensored` (Hardened Gen-2 `DEP4`)

Hardened Gen-2 Tinfoil Confidential Computing container and configuration for
`benthecarman/DeepSeek-V4.1-Flash-1214-uncensored@3f350fa866b86e1d97dec027dd6573c1be341bee`
running **`DEP4` (`TP1+DP4+EP4`, 4× NVIDIA B300)** on `vllm/vllm-openai:v0.35.0`.

## Key Architecture & Maple Delta over `tinfoilsh/inference@995511517b`

1. **Fail-Closed Dual-Key Bearer Auth at the Go 1.27.5 Sidecar Boundary (`sidecar/auth.go`):**
   - `SIDECAR_AUTH_MODE=dual-key` enforces constant-time SHA-256 bearer verification before request bodies are buffered or parsed:
     - `GET`/`HEAD /health`: unauthenticated (credential headers stripped).
     - `/metrics` (case/slash-folded): requires `METRICS_API_KEY` (`VLLM_API_KEY` returns `401`).
     - All other routes (`/v1/*`): require `VLLM_API_KEY` (`METRICS_API_KEY` returns `401`).
   - Startup fails closed if either key is empty or if `VLLM_API_KEY == METRICS_API_KEY`.
   - Both secrets are hashed in memory and unset/stripped from the environment before spawning the engine or supervisor: untrusted workers never hold credentials, vLLM's fail-open `AuthenticationMiddleware` never activates, and internal loopback liveness probes work seamlessly.
   - Credential headers (`Authorization`, `Proxy-Authorization`, `X-Api-Key`, `Cookie`) are stripped immediately after auth, which also makes `cache_salt.go` fail closed (`401`) if any `/v1/chat/completions` caller omits `cache_salt`/`user_cache_secret`.

2. **Trusted OpenSecret `X-Data-Parallel-Rank` (`0..3`) & Gen-2 `DEP4` Single-Use Workers:**
   - `sidecar/headers.go` + `policy.go` + `workers.go` + `gate.go` + `handoff.go`:
     - Validates `X-Data-Parallel-Rank` (`0..dpSize-1`) after `VLLM_API_KEY` auth (400 on invalid/out-of-range/multi-value when `dpSize > 1`), stores it in request context, strips `X-Data-Parallel-Rank` before the untrusted worker sees the request, binds it to the one-time `X-Tinfoil-Handoff` token, refuses any compromised worker sending non-nil `fieldDataParallelRank`, and stamps `fieldDataParallelRank` at the Go msgpack handoff gate.
     - Extends `policy/launch_flags.txt` (`data-parallel-size`), `policy/single_use_arguments.txt` (`--api-server-count 1`), `policy/launch.go` (`DataParallelSize`, DEP4 JSON keys), and `policy/routes.go` (`RouteChatCompletions` = `/v1/chat/completions` only).
   - `single_use/{engine,relay,core_client,supervisor}.py`:
     - `engine.py` enforces `--api-server-count 1` and `VLLM_USE_RUST_FRONTEND=0` so `vllm serve` stays in-process with `DPLBAsyncMPClient` (instead of spawning 4 child API servers that bypass `Relay`).
     - `relay.py` reports `"data_parallel_size"` in its greeting and validates `0 <= request.data_parallel_rank < dp_size` as belt-and-suspenders before dispatching to `DPLBAsyncMPClient`.
     - `core_client.py` + `supervisor.py` populate `engine_ranks_managed = tuple(range(dp_size))`, expose `get_engine_ranks()`, and scale default worker pool size across DP ranks.
   - Retains full Tinfoil Gen-2 confinement: `SIDECAR_REQUEST_POLICY=strict`, `SIDECAR_REQUEST_ROUTES=chat-completions`, `SIDECAR_WORKER_IDS=unique`, `SINGLE_USE_SECCOMP_REFUSE_UNLISTED=1`, Landlock ABI 5/6, MDWE, non-root engine `65534:65534`, `read_only: true`, `cap_add: [SETUID, SETGID, KILL]`, `SIDECAR_START_LIMIT_MINUTES=60`, `SIDECAR_END_PAUSE_SECONDS=60`.

3. **Ben's BF16 Attention Compatibility (Patch `0106`) & Track 2 Hardenings:**
   - Patch `0106` (`patches/0106-guard-bf16-wq-b-weight-scale-in-flash-mla-mega-attn.patch`) guards `self.wq_b.weight_scale` behind `getattr(..., None)` in `DeepseekV4MegaAttnAttention.__init__`.
   - Keeps all 11 Tinfoil v0.35.0 patches + 5 upstream cherry-picks + 2 FlashInfer patches + `0106` (19 total; zero fuzz; verified in `patches/SHA256SUMS`).
   - Activates patch `0015` (`VLLM_STRUCTURED_OUTPUT_STEP_SECONDS=0.5`, `VLLM_STRUCTURED_OUTPUT_MEAN_SECONDS=0.05`), sets `VLLM_MAX_N_SEQUENCES=8`, caps default generation with `"max_new_tokens": 131072` in `--override-generation-config`, and removes unused `/v1/responses` from both `shim.paths` and `SIDECAR_REQUEST_ROUTES`.

## Running Tests

```bash
# Go 1.27.5 sidecar unit tests (auth, DP rank gate stamping, policy, handoff, config compat)
(cd sidecar && go test -count=1 ./...)

# Patch integrity & Python unit tests (patch 0106 BF16 guard, DEP4 single_use, release invariants)
(cd patches && shasum -a 256 -c SHA256SUMS)
python3 -m unittest discover -s tests -v
```

See [`MPK-ROLLOUT-CHECKLIST.md`](./MPK-ROLLOUT-CHECKLIST.md) for the exact post-drain Modelwrap, build, attestation, and qualification procedure.
