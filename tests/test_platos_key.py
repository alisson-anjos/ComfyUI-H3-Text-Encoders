"""CPU-only synthetic unit tests for ComfyUI-H3TextEncoders."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

# Ensure project root and its parent are importable for both package & script imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent))

from calibrate_platos_key import align_prompt_features, load_prompts, split_train_val
from platos_key_core import apply_platos_key, evaluate_platos_key, fit_platos_key, load_platos_key, save_platos_key

# Import ComfyUI nodes via package loader (handling hyphenated directory name)
import importlib.util

def _load_nodes_module():
    pkg_name = "comfyui_platos_key"
    spec_init = importlib.util.spec_from_file_location(
        pkg_name,
        PROJECT_ROOT / "__init__.py",
        submodule_search_locations=[str(PROJECT_ROOT)],
    )
    pkg = importlib.util.module_from_spec(spec_init)
    sys.modules[pkg_name] = pkg
    spec_init.loader.exec_module(pkg)
    return sys.modules[f"{pkg_name}.nodes"]


nodes_mod = _load_nodes_module()


def _random_orthonormal(d_in: int, d_out: int, generator: torch.Generator) -> torch.Tensor:
    """Create an exact semi-orthogonal matrix R of shape [d_in, d_out]."""
    mat = torch.randn((max(d_in, d_out), max(d_in, d_out)), generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat)
    return q[:d_in, :d_out].contiguous()


class TestPlatosKey(unittest.TestCase):
    def test_exact_recovery_same_dim(self) -> None:
        g = torch.Generator().manual_seed(1234)
        n_train, n_val, d = 600, 100, 128
        true_R = _random_orthonormal(d, d, g)
        true_scale = 2.75
        true_donor_mean = torch.randn((d,), generator=g, dtype=torch.float64) * 0.5
        true_target_mean = torch.randn((d,), generator=g, dtype=torch.float64) * 1.2

        x_all = torch.randn((n_train + n_val, d), generator=g, dtype=torch.float64) + true_donor_mean
        y_all = ((x_all - true_donor_mean) @ true_R) * true_scale + true_target_mean

        key = fit_platos_key(x_all[:n_train], y_all[:n_train], save_dtype=torch.float32)
        metrics = evaluate_platos_key(x_all[n_train:], y_all[n_train:], key)

        self.assertGreater(metrics["cosine_mean"], 0.9999)
        self.assertGreater(metrics["r2"], 0.9999)
        self.assertAlmostEqual(float(key.scale.item()), true_scale, places=4)

    def test_exact_recovery_up_projection_subspace(self) -> None:
        """Simulates smaller donor -> larger target (e.g., Qwen 3.5 1.5B -> Qwen 3.5 9B)."""
        g = torch.Generator().manual_seed(5678)
        n_train, n_val = 800, 120
        d_donor, d_target = 64, 256

        true_R = _random_orthonormal(d_donor, d_target, g)  # R @ R.T = I_64
        true_scale = 1.85
        true_donor_mean = torch.randn((d_donor,), generator=g, dtype=torch.float64)
        true_target_mean = torch.randn((d_target,), generator=g, dtype=torch.float64)

        x_all = torch.randn((n_train + n_val, d_donor), generator=g, dtype=torch.float64) + true_donor_mean
        y_all = ((x_all - true_donor_mean) @ true_R) * true_scale + true_target_mean

        key = fit_platos_key(x_all[:n_train], y_all[:n_train], save_dtype=torch.float32)
        metrics = evaluate_platos_key(x_all[n_train:], y_all[n_train:], key)

        self.assertEqual(key.d_donor, d_donor)
        self.assertEqual(key.d_target, d_target)
        self.assertGreater(metrics["cosine_mean"], 0.9999)
        self.assertGreater(metrics["r2"], 0.9999)
        self.assertAlmostEqual(float(key.scale.item()), true_scale, places=4)

    def test_safetensors_roundtrip_and_comfy_node(self) -> None:
        g = torch.Generator().manual_seed(999)
        d_donor, d_target = 48, 96
        true_R = _random_orthonormal(d_donor, d_target, g)
        true_scale = 0.65
        true_donor_mean = torch.randn((d_donor,), generator=g, dtype=torch.float64)
        true_target_mean = torch.randn((d_target,), generator=g, dtype=torch.float64)

        x = torch.randn((400, d_donor), generator=g, dtype=torch.float64) + true_donor_mean
        y = ((x - true_donor_mean) @ true_R) * true_scale + true_target_mean

        key = fit_platos_key(
            x[:350],
            y[:350],
            metadata={"donor_model": "synthetic-donor", "target_model": "synthetic-target"},
            save_dtype=torch.float32,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            key_path = Path(tmpdir) / "test_key.safetensors"
            save_platos_key(key, key_path)
            loaded = load_platos_key(key_path)

            self.assertEqual(loaded.metadata["donor_model"], "synthetic-donor")
            self.assertTrue(torch.allclose(loaded.R, key.R))

            # Test ComfyUI PlatosKeyApply node on [B, T, D_donor] conditioning
            cond_in = x[350:370].reshape(2, 10, d_donor).to(torch.float32)
            expected = y[350:370].reshape(2, 10, d_target).to(torch.float32)
            pooled_in = x[350:352].to(torch.float32)

            conditioning = [[cond_in.clone(), {"pooled_output": pooled_in.clone(), "tag": "ok"}]]
            node = nodes_mod.PlatosKeyApply()
            (mapped_cond,) = node.apply(
                conditioning=conditioning,
                key_file="(none)",
                strength=1.0,
                key_path_override=str(key_path),
                apply_to_pooled=True,
            )

            out_tensor, out_dict = mapped_cond[0]
            self.assertEqual(tuple(out_tensor.shape), (2, 10, d_target))
            self.assertEqual(tuple(out_dict["pooled_output"].shape), (2, d_target))
            self.assertEqual(out_dict["tag"], "ok")

            cos = torch.nn.functional.cosine_similarity(out_tensor.reshape(-1, d_target), expected.reshape(-1, d_target), dim=-1)
            self.assertGreater(float(cos.mean().item()), 0.9999)

            # Verify strength=0.0 produces target_mean for cross-dim
            (zero_cond,) = node.apply(
                conditioning=conditioning,
                key_file="(none)",
                strength=0.0,
                key_path_override=str(key_path),
                apply_to_pooled=False,
            )
            self.assertTrue(torch.allclose(zero_cond[0][0], loaded.target_mean.expand_as(zero_cond[0][0]), atol=1e-5))

    def test_prompts_corpus_integrity(self) -> None:
        corpus_path = PROJECT_ROOT / "prompts_corpus.json"
        prompts = load_prompts(corpus_path)
        self.assertEqual(len(prompts), 200)
        self.assertEqual(len(set(prompts)), 200, "All prompts should be unique")

        with corpus_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        langs = {item["lang"] for item in raw["prompts"]}
        self.assertEqual(langs, {"en", "pt-BR"})

    def test_alignment_and_prompt_split(self) -> None:
        g = torch.Generator().manual_seed(42)
        donor_feats = [{"hidden": torch.randn((5, 16), generator=g)} for _ in range(20)]
        target_feats = [{"hidden": torch.randn((5, 32), generator=g)} for _ in range(20)]
        aligned = align_prompt_features(donor_feats, target_feats, align_mode="token")
        x_tr, y_tr, x_va, y_va = split_train_val(aligned, val_fraction=0.10, seed=42)
        self.assertEqual(x_tr.shape, (90, 16))
        self.assertEqual(y_tr.shape, (90, 32))
        self.assertEqual(x_va.shape, (10, 16))
        self.assertEqual(y_va.shape, (10, 32))

    def test_char_overlap_matrix_and_commutativity(self) -> None:
        import types
        pkg = types.ModuleType("h3te_test_pkg")
        pkg.__path__ = [str(PROJECT_ROOT)]
        sys.modules["h3te_test_pkg"] = pkg
        from h3te_test_pkg.nodes import _char_overlap_matrix

        # Target splits "Hello world" as ["Hello", " world"]; donor splits as ["Hel", "lo ", "wor", "ld"]
        q_offs = [(0, 5), (5, 11)]
        d_offs = [(0, 3), (3, 6), (6, 9), (9, 11)]
        A = _char_overlap_matrix(q_offs, d_offs)
        self.assertEqual(tuple(A.shape), (2, 4))
        self.assertTrue(torch.allclose(A.sum(dim=-1), torch.ones(2), atol=1e-6))
        # Exact linear commutativity: A @ ((H - dm) @ W + tm) == ((A @ H) - dm) @ W + tm
        g = torch.Generator().manual_seed(7)
        H = torch.randn((4, 16), generator=g)
        dm = torch.randn((16,), generator=g)
        tm = torch.randn((32,), generator=g)
        W = torch.randn((16, 32), generator=g)
        lhs = A @ ((H - dm) @ W + tm)
        rhs = ((A @ H) - dm) @ W + tm
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-5))

    def test_h3_token0_sink_injection_and_dropdown_exclusion(self) -> None:
        # 1. token0_sink file must never appear in the user key dropdown
        files = nodes_mod.discover_key_files()
        self.assertFalse(any("token0_sink" in f for f in files))

        # 2. 5120-dim conditioning with attenuated token 0 gets exact sink restored
        cond = torch.randn((1, 8, 5120), dtype=torch.float32) * 3.0
        cond_in = [[cond.clone(), {"tag": "h3"}]]
        out = nodes_mod._inject_h3_token0_sink(cond_in, d_target=5120, strength=1.0)
        out_t = out[0][0]
        tok0_rms = float(out_t[:, 0, :].pow(2).mean().sqrt().item())
        self.assertGreater(tok0_rms, 200.0)
        # Tokens 1..N must remain untouched
        self.assertTrue(torch.allclose(out_t[:, 1:, :], cond[:, 1:, :]))

        # 3. Non-5120 conditioning or strength=0 must not be modified
        out_zero = nodes_mod._inject_h3_token0_sink(cond_in, d_target=5120, strength=0.0)
        self.assertTrue(torch.allclose(out_zero[0][0], cond))

    def test_h3_vision_template_builder(self) -> None:
        tpl, imgs = nodes_mod._build_h3_vision_template(
            ref_items=[{"type": "image", "data": "IMG1"}, {"type": "audio"}, {"type": "image", "data": "IMG2"}]
        )
        self.assertEqual(
            tpl,
            "<Picture 1>: <|vision_start|><|image_pad|><|vision_end|><Audio 1>: <Picture 2>: <|vision_start|><|image_pad|><|vision_end|>{}",
        )
        self.assertEqual(imgs, ["IMG1", "IMG2"])

        tpl2, imgs2 = nodes_mod._build_h3_vision_template(images=["KF1", "KF2"], picture_label="Picture %d: ")
        self.assertEqual(
            tpl2,
            "Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>{}",
        )
        self.assertEqual(imgs2, ["KF1", "KF2"])

        tpl_g4, imgs_g4 = nodes_mod._build_h3_vision_template(
            ref_items=[{"type": "image", "data": "IMG1"}],
            vis_marker="<|image><|image|><image|>",
        )
        self.assertEqual(tpl_g4, "<Picture 1>: <|image><|image|><image|>{}")
        self.assertEqual(imgs_g4, ["IMG1"])

    def test_vis_lora_hooks_only_affect_vision_modules(self) -> None:
        import torch.nn as nn

        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.Module()
                self.visual.blocks = nn.ModuleList([nn.Module()])
                self.visual.blocks[0].attn = nn.Module()
                self.visual.blocks[0].attn.qkv = nn.Linear(8, 8, bias=False)
                self.vision_model = nn.Module()
                self.vision_model.encoder = nn.Module()
                self.vision_model.encoder.layers = nn.ModuleList([nn.Module()])
                self.vision_model.encoder.layers[0].mlp = nn.Module()
                self.vision_model.encoder.layers[0].mlp.down_proj = nn.Module()
                self.vision_model.encoder.layers[0].mlp.down_proj.linear = nn.Linear(8, 8, bias=False)
                self.language_model = nn.Module()
                self.language_model.proj = nn.Linear(8, 8, bias=False)

        m = DummyModel()
        x = torch.ones((1, 4, 8))
        base_q = m.visual.blocks[0].attn.qkv(x).clone()
        base_g = m.vision_model.encoder.layers[0].mlp.down_proj.linear(x).clone()
        base_t = m.language_model.proj(x).clone()

        pairs = {
            "visual.blocks.0.attn.qkv": (torch.ones((2, 8)), torch.ones((8, 2))),
            "encoder.layers.0.mlp.down_proj.linear": (torch.ones((2, 8)), torch.ones((8, 2))),
            "language_model.proj": (torch.ones((2, 8)), torch.ones((8, 2))),
        }
        with nodes_mod._apply_vis_lora_hooks(m, pairs, scale=1.0):
            out_q = m.visual.blocks[0].attn.qkv(x)
            out_g = m.vision_model.encoder.layers[0].mlp.down_proj.linear(x)
            out_t = m.language_model.proj(x)

        self.assertFalse(torch.allclose(out_q, base_q))
        self.assertFalse(torch.allclose(out_g, base_g))
        # Text module must NEVER be touched by vis_lora hooks!
        self.assertTrue(torch.allclose(out_t, base_t))

    def test_patch_clip_scales_text_adapter_independently_of_projection(self) -> None:
        from unittest.mock import patch

        class Donor:
            def __init__(self):
                self.cond_stage_model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
                self.cond_stage_model[0].weight.data.copy_(torch.eye(2))

            def encode_from_tokens(self, x):
                return {"cond": self.cond_stage_model(x)}

            def encode_from_tokens_scheduled(self, x):
                return [[self.encode_from_tokens(x)["cond"], {}]]

        values = torch.tensor([[[1., 2.], [3., 4.]]])
        key = fit_platos_key(torch.eye(2), torch.eye(2))
        pairs = {"0": (torch.eye(2), torch.eye(2))}
        with (
            patch.object(nodes_mod, "resolve_key_path", return_value=Path("test.safetensors")),
            patch.object(nodes_mod, "get_cached_key", return_value=key),
            patch.object(nodes_mod, "_load_te_lora_pairs", return_value=(pairs, 0.5)),
            patch.object(nodes_mod, "_load_vis_lora_pairs", return_value=({}, 1.0)),
            patch.object(nodes_mod, "_load_vision_proj", return_value=None),
            patch.object(nodes_mod, "_load_vision_start_sink", return_value=None),
        ):
            for multiplier in (0., 0.5, 1.):
                clip, = nodes_mod.PlatosKeyPatchCLIP().patch(
                    Donor(), "key", strength=0.75, text_lora_strength=multiplier, inject_token0_sink=False,
                )
                expected = nodes_mod.apply_platos_key(values * (1. + 0.5 * multiplier), key, strength=0.75)
                torch.testing.assert_close(clip.encode_from_tokens(values)["cond"], expected)
                torch.testing.assert_close(clip.encode_from_tokens_scheduled(values)[0][0], expected)
                self.assertFalse(clip.cond_stage_model[0]._forward_hooks)

    def test_hf_loader_keeps_separate_scales_when_cloned(self) -> None:
        from unittest.mock import patch

        with (
            patch.object(nodes_mod, "resolve_hf_text_encoder", return_value="example/local"),
            patch.object(nodes_mod, "resolve_key_path", return_value=Path("test.safetensors")),
            patch.object(nodes_mod, "get_cached_key", return_value=None),
            patch.object(nodes_mod, "_load_te_lora_pairs", return_value=({}, 0.5)),
            patch.object(nodes_mod, "_load_vis_lora_pairs", return_value=({}, 0.25)),
            patch.object(nodes_mod, "_load_vision_proj", return_value=None),
        ):
            clip, = nodes_mod.PlatosKeyHFTextEncoderLoader().load(
                "example/local", "key", strength=0.9, text_lora_strength=0., vision_lora_strength=1.5,
            )
        clone = clip.clone()
        self.assertEqual((clone.strength, clone.te_lora_scale, clone.vis_lora_scale), (0.9, 0., 0.375))

    def test_calibration_corpus_and_auto_node(self) -> None:
        from calibration_corpus import build_calibration_prompts, LANGUAGE_PRESETS
        for preset in LANGUAGE_PRESETS:
            ps = build_calibration_prompts(num_prompts=60, language_preset=preset)
            self.assertEqual(len(ps), 60)
            self.assertEqual(len(set(ps)), 60)
        self.assertIn("PlatosKeyCalibrateCLIP", nodes_mod.NODE_CLASS_MAPPINGS)

    def test_vision_folder_paired_and_multiref_loader(self) -> None:
        from PIL import Image
        import importlib
        cal_mod = importlib.import_module("ComfyUI-H3-Text-Encoders.calibrate_node")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img = Image.new("RGB", (64, 64), color=(120, 80, 200))
            # Multi-ref: scene_1.png + scene_2.png + scene.txt
            img.save(d / "scene_1.png")
            img.save(d / "scene_2.png")
            (d / "scene.txt").write_text("<Picture 1> talks to <Picture 2>.", encoding="utf-8")
            # 1:1 paired: solo.png + solo.txt (without <Picture 1> -> auto-prefixed)
            img.save(d / "solo.png")
            (d / "solo.txt").write_text("Warm cinematic portrait.", encoding="utf-8")
            # Image-only fallback
            img.save(d / "raw.png")

            samples, n_paired, n_total = cal_mod._load_vision_samples(d, max_images=16)
            self.assertEqual(n_total, 4)
            self.assertEqual(n_paired, 3)
            self.assertEqual(len(samples), 3)
            multi = [s for s in samples if len(s["tensors"]) == 2]
            self.assertEqual(len(multi), 1)
            self.assertIn("<Picture 2>", multi[0]["prompt"])
            solo = [s for s in samples if "Warm cinematic portrait." in s["prompt"]]
            self.assertEqual(len(solo), 1)
            self.assertIn("<Picture 1>", solo[0]["prompt"])

    def test_hf_loader_raw_mode_builds_clip(self) -> None:
        # '(none - raw unpatched)' feeds PlatosKeyCalibrateCLIP; it must not touch key-only state.
        orig_dl, orig_clip = nodes_mod._validate_and_download_hf_repo, nodes_mod._HFPlatosKeyCLIP
        nodes_mod._validate_and_download_hf_repo = lambda repo: repo
        nodes_mod._HFPlatosKeyCLIP = lambda **kw: kw
        try:
            (kw,) = nodes_mod.PlatosKeyHFTextEncoderLoader().load(text_encoder="hf:Qwen/Qwen3.5-0.8B", key_file="(none - raw unpatched)")
        finally:
            nodes_mod._validate_and_download_hf_repo, nodes_mod._HFPlatosKeyCLIP = orig_dl, orig_clip
        self.assertIsNone(kw["key"])
        self.assertIsNone(kw["vision_proj"])

    def test_donor_offsets_from_batchencoding_tokenizer(self) -> None:
        # transformers 5 fast tokenizers return BatchEncoding (a Mapping, not a dict)
        from transformers import BatchEncoding

        class _Tok:
            def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
                return BatchEncoding({"input_ids": [1, 2], "offset_mapping": [(0, 3), (3, 7)]})

        class _Wrapper:
            tokenizer = _Tok()

        self.assertEqual(nodes_mod._extract_donor_offsets(_Wrapper(), "Olá ação"), [(0, 3), (3, 7)])

    def test_stream_module_restores_original_cpu_storage(self) -> None:
        from qwen4_native import _stream_module

        mod = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.LayerNorm(4))
        mod.register_buffer("scale", torch.ones(4))
        orig_ptrs = {k: p.data.data_ptr() for k, p in mod.named_parameters()}
        orig_buf_ptr = mod.scale.data_ptr()
        target = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with _stream_module(mod, target):
            out = mod(torch.zeros(2, 8, device=target))
            self.assertEqual(out.device.type, target.type)
        for k, p in mod.named_parameters():
            self.assertEqual(p.device.type, "cpu")
            self.assertEqual(p.data.data_ptr(), orig_ptrs[k])
        self.assertEqual(mod.scale.device.type, "cpu")
        self.assertEqual(mod.scale.data_ptr(), orig_buf_ptr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
