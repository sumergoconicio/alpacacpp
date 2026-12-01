#!/usr/bin/env python3
"""Module: Alpaca.cpp Clairic Flash head GGUF exporter verification suite.
File: extensionalities/tests/test_export_clairic_head_gguf.py
Responsibility: Test quantization classification policy, reversible PyTorch-to-ggml
shape mapping (0-D scalar through 3-D), CLI parsing, source revision resolution,
GGUF KV metadata contract, and (when numpy and safetensors are installed) full
end-to-end synthetic FP32 and mixed Q8_0 GGUF export and GGUFReader round-trip
verification using the repository's own gguf-py package.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_clairic_head_gguf as exporter  # noqa: E402

_HAS_EXPORT_DEPS = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("safetensors") is not None
)


class TestClairicHeadExportPolicyAndContract(unittest.TestCase):
    """Pure-stdlib tests for quantization policy, shape inversion, CLI, and KV contract."""

    def test_repo_root_and_gguf_py_auto_resolution(self) -> None:
        """Verify ROOT and GGUF_PY_DIR resolve dynamically to this repository without hardcoded paths."""
        expected_root = Path(__file__).resolve().parents[2]
        self.assertEqual(exporter.ROOT, expected_root)
        self.assertEqual(exporter.GGUF_PY_DIR, expected_root / "gguf-py")
        self.assertTrue((exporter.GGUF_PY_DIR / "gguf" / "gguf_writer.py").is_file())

    def test_classify_q8_policy_all_categories(self) -> None:
        """Verify Stage 2 Q8_0 eligibility and FP32 retention across every tensor category."""
        # Eligible 2-D linear & MHA weights (inner dim % 32 == 0)
        q, role, _ = exporter.classify_tensor_q8_policy("bins.weight", [256, 4096])
        self.assertTrue(q)
        self.assertEqual(role, "linear_weight")

        q, role, _ = exporter.classify_tensor_q8_policy(
            "route_encoder.layers.0.self_attn.in_proj_weight", [3072, 1024]
        )
        self.assertTrue(q)
        self.assertEqual(role, "mha_linear_in_proj_weight")

        q, role, _ = exporter.classify_tensor_q8_policy(
            "route_encoder.layers.0.self_attn.out_proj.weight", [1024, 1024]
        )
        self.assertTrue(q)
        self.assertEqual(role, "mha_linear_out_proj_weight")

        # Explicit FP32 override pins an otherwise eligible linear weight
        q, role, _ = exporter.classify_tensor_q8_policy(
            "bins.weight", [256, 4096], extra_keep_fp32={"bins.weight"}
        )
        self.assertFalse(q)
        self.assertEqual(role, "override_fp32")

        # Non-linear 2-D embedding and lexical prototype buffers remain FP32
        for name, shape, expected_role in (
            ("kind_embedding.weight", [10, 1024], "nn.Embedding lookup table"),
            ("digit_rows", [10, 4096], "lexical prototype buffer"),
            ("month_rows", [12, 4096], "lexical prototype buffer"),
            ("sign_rows", [2, 4096], "lexical prototype buffer"),
        ):
            q, role, _ = exporter.classify_tensor_q8_policy(name, shape)
            self.assertFalse(q, msg=f"{name} must remain FP32")
            self.assertEqual(role, expected_role)

        # 2-D tensors whose inner width is not divisible by 32 remain FP32
        for name, shape in (("month_up", [32, 12]), ("sign_up", [32, 2]), ("small.weight", [32, 10])):
            q, role, _ = exporter.classify_tensor_q8_policy(name, shape)
            self.assertFalse(q)
            self.assertEqual(role, "2d_small_projection_parameter")

        # 2-D non-weight parameter remains FP32
        q, role, _ = exporter.classify_tensor_q8_policy("aux_buffer", [16, 64])
        self.assertFalse(q)
        self.assertEqual(role, "other_tensor")

        # 0-D scalar gate remains FP32
        q, role, _ = exporter.classify_tensor_q8_policy("route_gate", [])
        self.assertFalse(q)
        self.assertEqual(role, "scalar_gate_parameter")

        # 1-D biases, LayerNorm scales, and small vectors remain FP32
        for name, shape, expected_role in (
            ("bins.bias", [256], "bias_vector"),
            ("tag_bias", [2], "bias_vector"),
            ("route_norm.weight", [1024], "layernorm_weight"),
            ("lexical_scale", [3], "small_1d_parameter"),
            ("route_gate", [1], "small_1d_parameter"),
        ):
            q, role, _ = exporter.classify_tensor_q8_policy(name, shape)
            self.assertFalse(q)
            self.assertEqual(role, expected_role)

        # 3-D tensors remain FP32 regardless of inner width
        for shape in ([24, 32, 10], [4, 8, 32]):
            q, role, _ = exporter.classify_tensor_q8_policy("slot_up", shape)
            self.assertFalse(q)
            self.assertEqual(role, "3d_slot_projection_parameter")

    def test_reversible_shape_mapping_0d_1d_2d_3d(self) -> None:
        """Verify reversible pytorch_shape <-> ggml_ne mapping for 0-D, 1-D, 2-D, and 3-D."""
        cases = [
            ([], [1], [1]),
            ([1], [1], [1]),
            ([256], [256], [256]),
            ([256, 4096], [256, 4096], [4096, 256]),
            ([24, 32, 10], [24, 32, 10], [10, 32, 24]),
        ]
        for pt_shape, expected_writer_shape, expected_ne in cases:
            writer_shape, ggml_ne = exporter.pytorch_shape_to_gguf(pt_shape)
            self.assertEqual(writer_shape, expected_writer_shape)
            self.assertEqual(ggml_ne, expected_ne)
            restored = exporter.gguf_shape_to_pytorch(ggml_ne, recorded_pytorch_shape=pt_shape)
            self.assertEqual(restored, pt_shape)
            if pt_shape:
                self.assertEqual(exporter.gguf_shape_to_pytorch(ggml_ne), pt_shape)

        with self.assertRaises(ValueError):
            exporter.pytorch_shape_to_gguf([0, 32])
        with self.assertRaises(ValueError):
            exporter.pytorch_shape_to_gguf([-1])
        with self.assertRaises(ValueError):
            exporter.gguf_shape_to_pytorch([256, 4096], recorded_pytorch_shape=[256, 4096])

    def test_cli_argument_parsing_defaults_and_overrides(self) -> None:
        """Verify required CLI flags, defaults, and explicit overrides."""
        args = exporter.parse_args(["--source-dir", "/tmp/src", "--output-dir", "/tmp/out"])
        self.assertEqual(args.source_dir, Path("/tmp/src"))
        self.assertEqual(args.output_dir, Path("/tmp/out"))
        self.assertEqual(args.quant, "both")
        self.assertEqual(args.prefix, "clairic_head.")
        self.assertEqual(args.source_repo, "Cloudflare/clairic-flash")
        self.assertIsNone(args.source_revision)
        self.assertEqual(
            args.expected_backbone,
            "Xylolabs/clairic-flash-GGUF (Qwen3.5 9B / clairic-flash)",
        )
        self.assertEqual(args.f32_name, "clairic-flash-head-f32.gguf")
        self.assertEqual(args.q8_name, "clairic-flash-head-q8_0.gguf")
        self.assertFalse(args.write_prewrite_digests)
        self.assertEqual(args.keep_fp32, [])

        custom = exporter.parse_args([
            "--source-dir", "/tmp/s",
            "--output-dir", "/tmp/o",
            "--quant", "q8_0",
            "--prefix", "custom_head.",
            "--source-repo", "Org/model",
            "--source-revision", "deadbeef1234",
            "--expected-backbone", "CustomBackbone",
            "--f32-name", "head-f32.gguf",
            "--q8-name", "head-q8.gguf",
            "--write-prewrite-digests",
            "--keep-fp32", "bins.weight",
            "--keep-fp32", "route_in.weight",
        ])
        self.assertEqual(custom.quant, "q8_0")
        self.assertEqual(custom.prefix, "custom_head.")
        self.assertEqual(custom.source_repo, "Org/model")
        self.assertEqual(custom.source_revision, "deadbeef1234")
        self.assertEqual(custom.expected_backbone, "CustomBackbone")
        self.assertEqual(custom.f32_name, "head-f32.gguf")
        self.assertEqual(custom.q8_name, "head-q8.gguf")
        self.assertTrue(custom.write_prewrite_digests)
        self.assertEqual(custom.keep_fp32, ["bins.weight", "route_in.weight"])

    def test_resolve_source_revision_precedence(self) -> None:
        """Verify CLI revision > MODEL-SOURCE.json revision > 'unknown' fallback."""
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp)
            self.assertEqual(exporter.resolve_source_revision(src_dir), "unknown")

            (src_dir / "MODEL-SOURCE.json").write_text(
                json.dumps({"repo": "Cloudflare/clairic-flash", "revision": "abc123456789"}),
                encoding="utf-8",
            )
            self.assertEqual(exporter.resolve_source_revision(src_dir), "abc123456789")
            self.assertEqual(
                exporter.resolve_source_revision(src_dir, "override999"),
                "override999",
            )

            (src_dir / "MODEL-SOURCE.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                exporter.resolve_source_revision(src_dir)

    def test_gguf_metadata_kv_contract(self) -> None:
        """Verify all canonical GGUF KV metadata keys and validation checks."""
        config_raw = '{"hidden_size": 4096, "route_width": 1024}'
        tensor_map = [
            {"gguf_name": "clairic_head.bins.weight", "orig_name": "bins.weight"},
            {"gguf_name": "clairic_head.bins.bias", "orig_name": "bins.bias"},
        ]
        kv_q8 = exporter.build_gguf_metadata_kv(
            mode="q8_0",
            model_name="clairic-flash-head-q8_0",
            source_repo="Cloudflare/clairic-flash",
            source_revision="rev123",
            checkpoint_filename="clair_head.safetensors",
            checkpoint_sha256="0" * 64,
            expected_backbone=exporter.DEFAULT_EXPECTED_BACKBONE,
            gguf_py_commit="1" * 40,
            tensor_prefix="clairic_head.",
            tensor_count=2,
            quantized_count=1,
            fp32_count=1,
            config_raw=config_raw,
            tensor_map=tensor_map,
        )
        self.assertEqual(kv_q8["general.architecture"], "clairic_head")
        self.assertEqual(kv_q8["clairic_head.precision_profile"], "mixed_q8_0_f32")
        self.assertFalse(kv_q8["clairic_head.contains_lm_head"])
        self.assertEqual(kv_q8["clairic_head.config_json"], config_raw)
        self.assertEqual(json.loads(kv_q8["clairic_head.tensor_map_json"]), tensor_map)
        self.assertEqual(kv_q8["clairic_head.tensor_count"], 2)
        self.assertEqual(kv_q8["clairic_head.quantized_tensor_count"], 1)
        self.assertEqual(kv_q8["clairic_head.fp32_tensor_count"], 1)

        kv_f32 = exporter.build_gguf_metadata_kv(
            mode="f32",
            model_name="clairic-flash-head-f32",
            source_repo="Cloudflare/clairic-flash",
            source_revision="rev123",
            checkpoint_filename="clair_head.safetensors",
            checkpoint_sha256="0" * 64,
            expected_backbone=exporter.DEFAULT_EXPECTED_BACKBONE,
            gguf_py_commit="1" * 40,
            tensor_prefix="clairic_head.",
            tensor_count=2,
            quantized_count=0,
            fp32_count=2,
            config_raw=config_raw,
            tensor_map=tensor_map,
        )
        self.assertEqual(kv_f32["clairic_head.precision_profile"], "f32")

        with self.assertRaises(ValueError):
            exporter.build_gguf_metadata_kv(
                mode="q8_0",
                model_name="bad",
                source_repo="r",
                source_revision="rev",
                checkpoint_filename="clair_head.safetensors",
                checkpoint_sha256="0" * 64,
                expected_backbone="b",
                gguf_py_commit="c",
                tensor_prefix="clairic_head.",
                tensor_count=2,
                quantized_count=2,
                fp32_count=1,
                config_raw=config_raw,
                tensor_map=tensor_map,
            )


@unittest.skipUnless(_HAS_EXPORT_DEPS, "requires numpy and safetensors")
class TestClairicHeadSyntheticExport(unittest.TestCase):
    """End-to-end synthetic safetensors -> GGUF export and GGUFReader verification tests."""

    @staticmethod
    def _read_kv_value(reader: object, key: str) -> object:
        """Extract a decoded Python scalar or string from a repo GGUFReader field.

        Accepts:
            reader (GGUFReader): Opened GGUFReader instance.
            key (str): Metadata KV key name.

        Returns:
            object: Decoded string, bool, or integer value.
        """
        field = reader.fields[key]  # type: ignore[attr-defined]
        return field.contents()

    def _build_synthetic_source_dir(self, source_dir: Path) -> dict[str, object]:
        """Write a deterministic synthetic Clairic head checkpoint (no PyTorch required).

        Includes 0-D scalar, 1-D vectors/biases/norms, eligible 2-D linear/MHA weights,
        non-linear 2-D embeddings/prototypes, non-mod-32 2-D tensor, 3-D tensor, and
        an extra ``lm_head.weight`` that must be excluded on export.

        Accepts:
            source_dir (Path): Temporary directory to populate.

        Returns:
            dict[str, np.ndarray]: Expected exported FP32 tensors (excluding ``lm_head.weight``).
        """
        import numpy as np
        from safetensors.numpy import save_file

        rng = np.random.default_rng(20261202)
        expected_tensors: dict[str, np.ndarray] = {
            "scalar_gate": np.array(0.42, dtype=np.float32),
            "route_gate": np.array([0.75], dtype=np.float32),
            "bins.bias": rng.standard_normal((32,), dtype=np.float32),
            "route_norm.weight": rng.standard_normal((64,), dtype=np.float32),
            "bins.weight": rng.standard_normal((16, 64), dtype=np.float32),
            "route_encoder.layers.0.self_attn.in_proj_weight": rng.standard_normal((96, 64), dtype=np.float32),
            "route_encoder.layers.0.self_attn.out_proj.weight": rng.standard_normal((64, 64), dtype=np.float32),
            "kind_embedding.weight": rng.standard_normal((10, 64), dtype=np.float32),
            "digit_rows": rng.standard_normal((10, 64), dtype=np.float32),
            "month_rows": rng.standard_normal((12, 64), dtype=np.float32),
            "sign_rows": rng.standard_normal((2, 64), dtype=np.float32),
            "month_up": rng.standard_normal((32, 12), dtype=np.float32),
            "slot_up": rng.standard_normal((4, 8, 10), dtype=np.float32),
        }
        # Include lm_head.weight in the source safetensors to verify unconditional exclusion.
        all_source_tensors = dict(expected_tensors)
        all_source_tensors["lm_head.weight"] = rng.standard_normal((32, 64), dtype=np.float32)

        save_file(all_source_tensors, str(source_dir / "clair_head.safetensors"))
        config = {
            "hidden_size": 64,
            "bins": 32,
            "pointer_width": 32,
            "readout": "lexical",
            "route_width": 64,
            "route_layers": 1,
            "route_heads": 4,
            "slot_rank": 8,
            "estimate_lexical": True,
            "span_trim": True,
            "answer_slots": True,
            "answer_slot_routing": True,
            "number_groups": True,
            "number_pointer": True,
        }
        (source_dir / "clair_head_config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        (source_dir / "MODEL-SOURCE.json").write_text(
            json.dumps({"repo": "Cloudflare/clairic-flash", "revision": "synthetic-rev-001"}),
            encoding="utf-8",
        )
        return expected_tensors

    def test_end_to_end_synthetic_f32_and_q8_roundtrip(self) -> None:
        """Verify end-to-end F32 + Q8_0 export, GGUFReader round-trip, and manifest SHA-256."""
        import numpy as np

        exporter.ensure_gguf_py_on_path()
        import gguf
        from gguf import GGMLQuantizationType, GGUFReader

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "src"
            output_dir = tmp_path / "out"
            source_dir.mkdir()
            expected_tensors = self._build_synthetic_source_dir(source_dir)
            config_raw = (source_dir / "clair_head_config.json").read_text(encoding="utf-8")

            rc = exporter.main([
                "--source-dir", str(source_dir),
                "--output-dir", str(output_dir),
                "--quant", "both",
                "--write-prewrite-digests",
            ])
            self.assertEqual(rc, 0)

            f32_path = output_dir / exporter.DEFAULT_F32_NAME
            q8_path = output_dir / exporter.DEFAULT_Q8_NAME
            f32_manifest_path = output_dir / "clairic-flash-head-f32.manifest.json"
            q8_manifest_path = output_dir / "clairic-flash-head-q8_0.manifest.json"
            prewrite_path = output_dir / "prewrite_q8_digests.json"

            for path in (f32_path, q8_path, f32_manifest_path, q8_manifest_path, prewrite_path):
                self.assertTrue(path.is_file(), msg=f"Missing expected output: {path}")

            f32_manifest = json.loads(f32_manifest_path.read_text(encoding="utf-8"))
            q8_manifest = json.loads(q8_manifest_path.read_text(encoding="utf-8"))
            prewrite = json.loads(prewrite_path.read_text(encoding="utf-8"))

            # Verify file-level SHA-256 and size in both manifests
            self.assertEqual(f32_manifest["gguf_sha256"], exporter.sha256_file(f32_path))
            self.assertEqual(f32_manifest["gguf_size_bytes"], f32_path.stat().st_size)
            self.assertEqual(q8_manifest["gguf_sha256"], exporter.sha256_file(q8_path))
            self.assertEqual(q8_manifest["gguf_size_bytes"], q8_path.stat().st_size)
            self.assertEqual(prewrite["gguf_sha256"], q8_manifest["gguf_sha256"])

            # Verify F32 GGUF via GGUFReader (lossless round-trip including 0-D and 3-D)
            r_f32 = GGUFReader(str(f32_path))
            self.assertEqual(self._read_kv_value(r_f32, "general.architecture"), "clairic_head")
            self.assertEqual(self._read_kv_value(r_f32, "clairic_head.precision_profile"), "f32")
            self.assertEqual(self._read_kv_value(r_f32, "clairic_head.source_revision"), "synthetic-rev-001")
            self.assertFalse(self._read_kv_value(r_f32, "clairic_head.contains_lm_head"))
            self.assertEqual(self._read_kv_value(r_f32, "clairic_head.config_json"), config_raw)

            f32_tmap = json.loads(self._read_kv_value(r_f32, "clairic_head.tensor_map_json"))
            self.assertEqual(len(f32_tmap), len(expected_tensors))
            self.assertEqual(len(r_f32.tensors), len(expected_tensors))
            f32_by_name = {t.name: t for t in r_f32.tensors}
            self.assertNotIn("clairic_head.lm_head.weight", f32_by_name)

            for entry in f32_tmap:
                orig = expected_tensors[entry["orig_name"]]
                tensor = f32_by_name[entry["gguf_name"]]
                self.assertEqual(tensor.tensor_type, GGMLQuantizationType.F32)
                self.assertEqual([int(d) for d in tensor.shape], entry["ggml_ne"])
                restored_shape = exporter.gguf_shape_to_pytorch(
                    [int(d) for d in tensor.shape],
                    recorded_pytorch_shape=entry["pytorch_shape"],
                )
                self.assertEqual(restored_shape, list(orig.shape))
                raw_bytes = bytes(tensor.data.tobytes())
                self.assertEqual(exporter.sha256_bytes(raw_bytes), entry["stored_sha256"])
                restored_arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(orig.shape)
                self.assertTrue(np.array_equal(restored_arr, orig))

            # Verify Q8_0 GGUF via GGUFReader (exact Q8_0 packed bytes + retained F32)
            r_q8 = GGUFReader(str(q8_path))
            self.assertEqual(self._read_kv_value(r_q8, "general.architecture"), "clairic_head")
            self.assertEqual(
                self._read_kv_value(r_q8, "clairic_head.precision_profile"),
                "mixed_q8_0_f32",
            )
            self.assertEqual(self._read_kv_value(r_q8, "clairic_head.quantized_tensor_count"), 3)
            self.assertEqual(
                self._read_kv_value(r_q8, "clairic_head.fp32_tensor_count"),
                len(expected_tensors) - 3,
            )

            expected_q8_names = {
                "bins.weight",
                "route_encoder.layers.0.self_attn.in_proj_weight",
                "route_encoder.layers.0.self_attn.out_proj.weight",
            }
            q8_tmap = json.loads(self._read_kv_value(r_q8, "clairic_head.tensor_map_json"))
            q8_by_name = {t.name: t for t in r_q8.tensors}
            self.assertNotIn("clairic_head.lm_head.weight", q8_by_name)

            for entry in q8_tmap:
                orig_name = entry["orig_name"]
                orig = expected_tensors[orig_name]
                tensor = q8_by_name[entry["gguf_name"]]
                raw_bytes = bytes(tensor.data.tobytes())
                self.assertEqual([int(d) for d in tensor.shape], entry["ggml_ne"])
                self.assertEqual(exporter.sha256_bytes(raw_bytes), entry["stored_sha256"])
                self.assertEqual(
                    prewrite["tensors"][entry["gguf_name"]]["stored_sha256"],
                    entry["stored_sha256"],
                )

                if orig_name in expected_q8_names:
                    self.assertTrue(entry["quantized"])
                    self.assertEqual(tensor.tensor_type, GGMLQuantizationType.Q8_0)
                    expected_q = np.ascontiguousarray(
                        gguf.quants.quantize(orig, GGMLQuantizationType.Q8_0),
                        dtype=np.uint8,
                    )
                    self.assertEqual(raw_bytes, expected_q.tobytes(order="C"))
                    deq = gguf.quants.dequantize(
                        np.frombuffer(raw_bytes, dtype=np.uint8).reshape(expected_q.shape),
                        GGMLQuantizationType.Q8_0,
                    )
                    max_abs_err = float(np.max(np.abs(deq - orig)))
                    self.assertLess(max_abs_err, 0.05)
                else:
                    self.assertFalse(entry["quantized"])
                    self.assertEqual(tensor.tensor_type, GGMLQuantizationType.F32)
                    restored_arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(orig.shape)
                    self.assertTrue(np.array_equal(restored_arr, orig))

    def test_quant_mode_single_and_keep_fp32_override(self) -> None:
        """Verify --quant q8_0 emits only Q8_0 and --keep-fp32 pins specified weights to F32."""
        exporter.ensure_gguf_py_on_path()
        from gguf import GGMLQuantizationType, GGUFReader

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "src"
            output_dir = tmp_path / "out"
            source_dir.mkdir()
            self._build_synthetic_source_dir(source_dir)

            rc = exporter.main([
                "--source-dir", str(source_dir),
                "--output-dir", str(output_dir),
                "--quant", "q8_0",
                "--keep-fp32", "bins.weight",
                "--q8-name", "custom-head-q8.gguf",
            ])
            self.assertEqual(rc, 0)
            self.assertFalse((output_dir / exporter.DEFAULT_F32_NAME).exists())
            self.assertFalse((output_dir / "prewrite_q8_digests.json").exists())

            q8_path = output_dir / "custom-head-q8.gguf"
            self.assertTrue(q8_path.is_file())
            self.assertTrue((output_dir / "custom-head-q8.manifest.json").is_file())

            reader = GGUFReader(str(q8_path))
            self.assertEqual(self._read_kv_value(reader, "clairic_head.quantized_tensor_count"), 2)
            by_name = {t.name: t for t in reader.tensors}
            self.assertEqual(by_name["clairic_head.bins.weight"].tensor_type, GGMLQuantizationType.F32)


if __name__ == "__main__":
    unittest.main()
