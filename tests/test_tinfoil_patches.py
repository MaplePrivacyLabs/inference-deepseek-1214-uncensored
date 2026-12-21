"""Tests for the stdlib-only unified-diff patch applier and 24-patch DS4.1-uncensored bundle."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = ROOT / "patches"
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402

ACTIVE_VLLM_PATCHES = (
    "0008-fail-one-request-on-unusable-multimodal-input.patch",
    "0011-clear-every-newly-allocated-cache-block.patch",
    "0012-encode-each-requests-media-in-a-batch-of-its-own.patch",
    "0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch",
    "0014-wait-for-a-graph-captures-stream-before-it-ends.patch",
    "0015-bound-the-time-a-requests-grammar-may-take.patch",
    "0017-time-speculative-steps-with-events-that-stay-timeable.patch",
    "0021-fail-a-start-that-must-find-its-kernel-choices.patch",
    "0022-replay-recorded-attention-metadata-builds-on-deepseek-v41-decode.patch",
    "0048-name-the-kernel-in-the-sparse-mla-decode-launch.patch",
    "0054-write-the-mla-prefill-output-in-place.patch",
    "0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch",
    "0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch",
    "0101-upstream-69945-fix-cuda-fallback-under-cc.patch",
    "0102-upstream-73524-deepseek-dont-stream-unwrapped-wrapper-key.patch",
    "0103-upstream-73288-deepseek-singular-dsml-opener.patch",
    "0104-upstream-73873-deepseek-v41-guard-orphan-dsml.patch",
    "0105-upstream-73387-bound-deepseek-v41-tool-schema-expansion.patch",
    "0106-guard-bf16-wq-b-weight-scale-in-flash-mla-mega-attn.patch",
    "0107-upstream-60233-fix-sanitize-message-redos.patch",
    "0108-upstream-69078-validate-image-file-sizes-before-loading.patch",
    "0109-upstream-69846-harden-decoded-image-size-checks.patch",
)

ACTIVE_FLASHINFER_PATCHES = (
    "flashinfer/0007-flashinfer-globaltimer-include.patch",
    "flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch",
)


class TinfoilPatchBundleTests(unittest.TestCase):
    def test_vendored_sha256sums_match_all_25_files(self):
        sums_path = PATCHES_DIR / "SHA256SUMS"
        self.assertTrue(sums_path.is_file())
        entries = 0
        for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            expected_hash, rel = line.split(None, 1)
            target = PATCHES_DIR / rel
            self.assertTrue(target.is_file(), f"Missing file listed in SHA256SUMS: {rel}")
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual_hash, expected_hash, f"Checksum mismatch for {rel}")
            entries += 1
        self.assertEqual(entries, 25)

    def test_all_24_vendored_patches_parse_cleanly(self):
        for rel in ACTIVE_VLLM_PATCHES:
            with self.subTest(patch=rel):
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    (PATCHES_DIR / rel).read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("vllm/"), diff.rel_path)

        for rel in ACTIVE_FLASHINFER_PATCHES:
            with self.subTest(patch=rel):
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    (PATCHES_DIR / rel).read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("flashinfer/"), diff.rel_path)

    def test_all_22_vllm_patches_apply_zero_fuzz_to_stock_v035_if_present(self):
        vllm_git = Path(
            "/Users/anthony/.gemini/antigravity-cli/brain/"
            "e5b8a92f-1117-40ff-ad2f-2068db3f9bb5/scratch/vllm-researcher/vllm-v035-test"
        )
        if not (vllm_git / ".git").exists():
            self.skipTest("Local vLLM v0.35.0 git reference checkout not present")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = subprocess.run(
                ["git", "-C", str(vllm_git), "archive", "4cc0dd4cb95e7cbe783e2532778520cfda95b914", "vllm"],
                capture_output=True,
                check=True,
            )
            subprocess.run(["tar", "-x", "-C", str(root)], input=archive.stdout, check=True)
            for rel in ACTIVE_VLLM_PATCHES:
                with self.subTest(patch=rel):
                    written = apply_tinfoil_patches.apply_patch_file(root, PATCHES_DIR / rel)
                    self.assertTrue(len(written) >= 1)


if __name__ == "__main__":
    unittest.main()
