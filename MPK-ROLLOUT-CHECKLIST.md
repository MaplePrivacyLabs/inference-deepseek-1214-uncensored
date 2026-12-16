# MPK & Rollout Checklist — `DeepSeek-V4.1-Flash-1214-uncensored` (Gen-2 `DEP4`)

> **DO NOT run live Modelwrap, GHCR publish, or `i04` deployment until Step 1 (`i04` drain) is live in Prod and `@coordinator` approves.**

## 1. Checkpoint & Weight Verification Summary

- **Hugging Face Repo:** `benthecarman/DeepSeek-V4.1-Flash-1214-uncensored`
- **Pinned Commit:** `3f350fa866b86e1d97dec027dd6573c1be341bee`
- **Tensor Layout (`model.safetensors.index.json`):**
  - `95,925` total tensors across `48` top-level shards (`model-00001-of-00048.safetensors`..`model-00048-of-00048.safetensors`).
  - `160` modified attention projection tensors across layers `0..39` (`attn.{wq_a,wkv,wq_b,wo_b}`) promoted from MXFP8 to **BF16** (zero `.scale` tensors for those 160 layers).
  - `config.json` `quantization_config.ignored_layers` contains `800` exact entries covering all 4 prefix variants × 5 names (`wkv`, `fused_wqa_wkv`, `wo_b`, `wq_a`, `wq_b`) across layers `0..39`.
  - All `95,765` remaining tensors — including all 40 `attn.wo_a.{weight,scale}` (MXFP8), all 8 `indexer.wq_b.{weight,scale}` (MXFP8), all 384 routed MoE experts (NVFP4), all Engram weights, and all 3 DSpark MTP layers `mtp.{0..2}` (MXFP8) — are untouched.
- **`lora/` Directory Safety Proof (`--safetensors-load-strategy prefetch`):**
  - Repo contains `lora/adapter_config.json` (1.2 KB) and `lora/adapter_model.safetensors` (304 MB).
  - Verified in `vllm/model_executor/model_loader/default_loader.py:234-289`:
    1. `glob.glob(os.path.join(hf_folder, "*.safetensors"))` is **non-recursive** (matches top-level shards only; never descends into `lora/`).
    2. `filter_duplicate_safetensors_files` further restricts loaded files strictly to shard filenames present in `model.safetensors.index.json` (`weight_map.values()`).
  - Therefore `lora/` is **100% safely ignored** by `--safetensors-load-strategy prefetch` without requiring `--ignore-patterns` (though `lora/` adds ~304 MB to the MPK pack size, ~0.06% of the ~510 GB pack).
- **vLLM `v0.35.0` `vllm/models/deepseek_v41/` BF16 Audit:**
  - **1 guaranteed crash fixed by Patch `0106`**: `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:229` unconditionally called `permute_on_load(self.wq_b.weight_scale, q_perm, dim=0)`, which throws `AttributeError` when `wq_b` uses `UnquantizedLinearMethod` (BF16). Patch `0106` guards `getattr(self.wq_b, "weight_scale", None)` so BF16 `wq_b` permutes `weight` cleanly while MXFP8 `wq_b` continues permuting both `weight` and `weight_scale`.
  - **All other sites verified safe for BF16 `{wq_a,wkv,wq_b,wo_b,fused_wqa_wkv}`**:
    - `quant_config.py:252-258`: exact `ignored_layers` match routes layers `0..39` `{fused_wqa_wkv,wq_b,wo_b}` to `UnquantizedLinearMethod()`, leaving `wo_a`, `indexer.wq_b`, and `mtp.{0..2}` MXFP8.
    - `attention.py:894-933`: `_can_fuse_query_quant` checks `can_fuse_query_quant([self.wq_b, ...])` → `False` for BF16 `wq_b`, cleanly using `fused_q_kv_rmsnorm` (BF16 `qr`) consumed directly by BF16 `wq_b` and dynamically quantized by MXFP8 `indexer.wq_b`.
    - `flash_mla_mega_attn.py:307-331`: `_can_quantize_o_proj` checks `can_fuse_query_quant([self.wo_b])` → `False` for BF16 `wo_b`, so `fp8_einsum` (consuming MXFP8 `wo_a.{weight,weight_scale}`) outputs BF16 `z` straight into `self._wo_b_proj(z)`.
    - `nvidia/ops/o_proj.py:32-52`: `_can_fuse_wo_a` checks `get_input_quant_key(layer.wo_b) == kMxfp8Dynamic` → `False` for BF16 `wo_b`.
    - `common/ops/fused_layout.py:60-74`: `_bytes_view` handles 2-byte BF16 `wq_b.weight` directly; `composed_weight_loader` wraps `ModelWeightParameter.weight_loader` cleanly.
    - `nvidia/dspark.py:176-191`, `nvidia/model.py:1615-1734`, `nvidia/specialized_decode/__init__.py:93-96`, `common/engram.py`: all verified safe.

---

## 2. Pre-Flight Prerequisites (Before Running Any Live Command)

1. Confirm Step 1 (`i04` drain) is merged, deployed to Prod via `os-deploy`, and `i04` shows `0` running/waiting requests with zero post-cutoff Prod traffic.
2. Confirm `i04` (`titanium-5` host) is **stopped** and check free disk space on `titanium-5` for a second ~511 GB schema-2 MPK pack.
3. Confirm BWS access to `tinfoil_hf_read_token` in project `tinfoil-maple-admin` (`3f176542-a7f1-45bd-a22d-b4e6013a392f`).

---

## 3. Exact Modelwrap Command (Run Once `i04` Is Drained & Approved)

> **CRITICAL STANDING RULE (Dec 14, 2026):** **ALWAYS pass `--hf-token-file` with `tinfoil_hf_read_token`, even for public Hugging Face repos!** Anonymous Modelwrap jobs stall `>2 hours` on HF CDN throttling and Tinfoil has no job-cancel API (`DELETE` returns `409 CONFLICT`). Authenticated wrapping finishes ~510 GB in ~10–12 minutes (~800 MB/s).

```bash
# Write HF read token to a 0600 temporary file (never echo to stdout/logs)
umask 077
HF_TOKEN_FILE="$(mktemp)"
trap 'rm -f "$HF_TOKEN_FILE"' EXIT
# Populate "$HF_TOKEN_FILE" from BWS item `tinfoil_hf_read_token` (project `tinfoil-maple-admin`)

tinfoil model wrap benthecarman/DeepSeek-V4.1-Flash-1214-uncensored \
  --commit 3f350fa866b86e1d97dec027dd6573c1be341bee \
  --host titanium-5 \
  --hf-token-file "$HF_TOKEN_FILE" \
  --wait
```

Record the exact output MPK tuple `<64-hex-hash>_<bytes>_<uuid>` (schema 2).

---

## 4. Reproducible OCI Image Build & Release Pinning

1. Create public repo `MaplePrivacyLabs/inference-deepseek-1214-uncensored` (only after coordinator approval) and push verified staging files + GitHub Actions release workflow (`tinfoil-release.yml`, `SOURCE_DATE_EPOCH=0`, `--platform linux/amd64`).
2. Run local verification before tagging:
   ```bash
   (cd sidecar && go test -count=1 ./...)
   (cd patches && shasum -a 256 -c SHA256SUMS)
   python3 -m unittest discover -s tests -v
   ```
3. Build & publish immutable GHCR digest (`ghcr.io/mapleprivacylabs/inference-deepseek-1214-uncensored@sha256:<digest>`).
4. Pin MPK, GHCR digest, and GitHub provenance into `tinfoil-config.json` and emit RFC 8785 canonical JSON:
   ```bash
   python3 scripts/pin_release.py \
     --mpk "<HASH>_<BYTES>_<UUID>" \
     --image-digest "sha256:<IMAGE_DIGEST>" \
     --provenance-repository-id "<GITHUB_REPO_ID>" \
     --provenance-workflow "tinfoil-release.yml" \
     --provenance-ref "refs/tags/v0.1.0" \
     --provenance-commit "<40-HEX-COMMIT>" \
     --emit-canonical tinfoil-config.canonical.json \
     tinfoil-config.json
   ```
5. Validate strictly (no placeholders):
   ```bash
   python3 check_config.py --require-pinned-image --require-provenance tinfoil-config.json
   ```

---

## 5. Deploy to `i04` (`titanium-5`), Attest, and Qualify

> **CRITICAL STANDING RULE:** NEVER use `tinfoil container deploy --config` on a stopped `source=local` CVM (it silently ignores `--config`). ALWAYS use `tinfoil container update --config` and verify with `tinfoil attestation verify --config`.

```bash
# 1. Update stopped i04 CVM with pinned config
tinfoil container update <i04-uuid> --config tinfoil-config.json

# 2. Start & wait for /health (note: Gen-2 liveness holds /health at 503 until the first real 1-token probe completes!)
tinfoil container start <i04-uuid>

# 3. Cryptographically verify SEV-SNP HOST_DATA + config + GPU CC attestation
tinfoil attestation verify https://i04.tfinf.maple.ai --config tinfoil-config.json

# 4. Run Stage-0 live qualification gate (auth matrix, unsalted 401, DP ranks 0..3 & out-of-range 400,
#    /v1/responses 404, 7 reasoning_effort tiers, streaming parallel DSML tools, vision/0008/0012,
#    multi-turn stability, long-context needle recall, DSpark metrics)
python3 scripts/stage0_qualify.py \
  --url https://i04.tfinf.maple.ai \
  --model deepseek-v4-1-flash-1214-uncensored
```
