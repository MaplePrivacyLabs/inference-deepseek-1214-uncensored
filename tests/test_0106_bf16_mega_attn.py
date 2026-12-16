"""Unit tests for Patch 0106: BF16 wq_b missing weight_scale in FlashMLA mega attention."""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
PATCH_0106 = ROOT / "patches" / "0106-guard-bf16-wq-b-weight-scale-in-flash-mla-mega-attn.patch"
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402

# Minimal faithful slice of stock vLLM v0.35.0 flash_mla_mega_attn.py __init__
# around lines 214-237 so this test runs anywhere without GPU/torch dependencies.
STOCK_MEGA_ATTN_SNIPPET = """\
class DeepseekV4MegaAttnAttention(DeepseekV4FlashMLAAttention):
    def __init__(self, vllm_config, *args, **kwargs) -> None:
        super().__init__(vllm_config, *args, **kwargs)
        self.n_wv_group = self.padded_heads // WV_GROUP_SIZE
        q_perm = q_fused_permutation(self.n_local_heads, self.head_dim)
        permute_on_load(self.wq_b.weight, q_perm, dim=0)
        permute_on_load(self.wq_b.weight_scale, q_perm, dim=0)
        o_perm = o_fused_permutation(WV_GROUP_SIZE, self.head_dim)
        permute_on_load(self.wo_a.weight, o_perm, dim=1)
        o_chunk_perm = o_fused_chunk_permutation(WV_GROUP_SIZE, self.head_dim)
        permute_on_load(self.wo_a.weight_scale, o_chunk_perm, dim=1)
"""


def _build_class(source: str, calls: list[tuple[str, str, int]]):
    class Base:
        def __init__(self, vllm_config, *, wq_b, wo_a):
            self.padded_heads = 64
            self.n_local_heads = 64
            self.head_dim = 512
            self.wq_b = wq_b
            self.wo_a = wo_a

    ns = {
        "DeepseekV4FlashMLAAttention": Base,
        "WV_GROUP_SIZE": 8,
        "q_fused_permutation": lambda h, d: f"q_perm({h},{d})",
        "o_fused_permutation": lambda g, d: f"o_perm({g},{d})",
        "o_fused_chunk_permutation": lambda g, d: f"o_chunk_perm({g},{d})",
        "permute_on_load": lambda param, perm, dim: calls.append((param, perm, dim)),
    }
    exec(compile(source, "<mega_attn_test>", "exec"), ns)
    return ns["DeepseekV4MegaAttnAttention"]


class Patch0106BF16MegaAttnTests(unittest.TestCase):
    def _patched_snippet(self) -> str:
        diffs = apply_tinfoil_patches.parse_unified_diff(PATCH_0106.read_text(encoding="utf-8"))
        self.assertEqual(len(diffs), 1)
        self.assertEqual(
            diffs[0].rel_path, "vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py"
        )
        patched = apply_tinfoil_patches.apply_hunks_to_text(
            diffs[0].rel_path, STOCK_MEGA_ATTN_SNIPPET, diffs[0].hunks
        )
        ast.parse(patched)
        return patched

    def test_stock_v035_crashes_on_bf16_wq_b_without_weight_scale(self):
        calls: list[tuple[str, str, int]] = []
        cls = _build_class(STOCK_MEGA_ATTN_SNIPPET, calls)
        bf16_wq_b = SimpleNamespace(weight="wq_b.bf16.weight")
        mxfp8_wo_a = SimpleNamespace(weight="wo_a.fp8.weight", weight_scale="wo_a.fp8.scale")
        with self.assertRaises(AttributeError):
            cls(None, wq_b=bf16_wq_b, wo_a=mxfp8_wo_a)

    def test_patched_handles_bf16_wq_b_and_permutes_weight_only(self):
        patched = self._patched_snippet()
        calls: list[tuple[str, str, int]] = []
        cls = _build_class(patched, calls)
        bf16_wq_b = SimpleNamespace(weight="wq_b.bf16.weight")
        mxfp8_wo_a = SimpleNamespace(weight="wo_a.fp8.weight", weight_scale="wo_a.fp8.scale")
        layer = cls(None, wq_b=bf16_wq_b, wo_a=mxfp8_wo_a)
        self.assertEqual(layer.n_wv_group, 8)
        self.assertEqual(
            calls,
            [
                ("wq_b.bf16.weight", "q_perm(64,512)", 0),
                ("wo_a.fp8.weight", "o_perm(8,512)", 1),
                ("wo_a.fp8.scale", "o_chunk_perm(8,512)", 1),
            ],
        )

    def test_patched_preserves_mxfp8_wq_b_weight_scale_permutation(self):
        patched = self._patched_snippet()
        calls: list[tuple[str, str, int]] = []
        cls = _build_class(patched, calls)
        mxfp8_wq_b = SimpleNamespace(weight="wq_b.fp8.weight", weight_scale="wq_b.fp8.scale")
        mxfp8_wo_a = SimpleNamespace(weight="wo_a.fp8.weight", weight_scale="wo_a.fp8.scale")
        cls(None, wq_b=mxfp8_wq_b, wo_a=mxfp8_wo_a)
        self.assertEqual(
            calls,
            [
                ("wq_b.fp8.weight", "q_perm(64,512)", 0),
                ("wq_b.fp8.scale", "q_perm(64,512)", 0),
                ("wo_a.fp8.weight", "o_perm(8,512)", 1),
                ("wo_a.fp8.scale", "o_chunk_perm(8,512)", 1),
            ],
        )

    def test_patched_handles_explicit_none_weight_scale(self):
        patched = self._patched_snippet()
        calls: list[tuple[str, str, int]] = []
        cls = _build_class(patched, calls)
        wq_b = SimpleNamespace(weight="wq_b.bf16.weight", weight_scale=None)
        wo_a = SimpleNamespace(weight="wo_a.fp8.weight", weight_scale="wo_a.fp8.scale")
        cls(None, wq_b=wq_b, wo_a=wo_a)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0][0], "wq_b.bf16.weight")

    def test_patch_0106_applies_atomically_via_apply_patch_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py"
            target.parent.mkdir(parents=True)
            target.write_text(STOCK_MEGA_ATTN_SNIPPET, encoding="utf-8")
            written = apply_tinfoil_patches.apply_patch_file(root, PATCH_0106)
            self.assertEqual(written, [target])
            self.assertIn('getattr(self.wq_b, "weight_scale", None)', target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
