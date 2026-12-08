"""Unit tests for Clairvoyance-2b GGUF adapter packaging, audit, and readout math."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_clairvoyance_2b_gguf as exp  # noqa: E402


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "lfm3",
    general_type: str = "adapter",
    adapter_type: str = "lora",
    alpha: float = 8.0,
    q8_count: int = 153,
    f16_count: int = 153,
) -> None:
    kvs = [
        ("general.architecture", exp.GGUF_TYPE_STRING, arch),
        ("general.type", exp.GGUF_TYPE_STRING, general_type),
        ("adapter.type", exp.GGUF_TYPE_STRING, adapter_type),
        ("adapter.lora.alpha", exp.GGUF_TYPE_FLOAT32, alpha),
    ]
    total_tensors = q8_count + f16_count
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, total_tensors, len(kvs)))
        for key, vtype, val in kvs:
            f.write(_pack_gguf_str(key))
            f.write(struct.pack("<I", vtype))
            if vtype == exp.GGUF_TYPE_STRING:
                f.write(_pack_gguf_str(val))
            elif vtype == exp.GGUF_TYPE_FLOAT32:
                f.write(struct.pack("<f", val))
        offset = 0
        for i in range(q8_count):
            f.write(_pack_gguf_str(f"blk.{i}.lora_a"))
            f.write(struct.pack("<IQQ", 2, 2048, 4))
            f.write(struct.pack("<IQ", 8, offset))  # Q8_0
            offset += 1024
        for i in range(f16_count):
            f.write(_pack_gguf_str(f"blk.{i}.lora_b"))
            f.write(struct.pack("<IQQ", 2, 4, 2048))
            f.write(struct.pack("<IQ", 1, offset))  # F16
            offset += 1024


class TestClairvoyance2bDecisions(unittest.TestCase):
    def test_synthetic_gguf_audit_pass_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            good = tmp_dir / "good.gguf"
            _write_synthetic_gguf(good)
            audit = exp.audit_gguf_adapter(good)
            self.assertEqual(audit["gguf_version"], 3)
            self.assertEqual(audit["tensor_count"], 306)
            self.assertEqual(audit["metadata"]["general.architecture"], "lfm3")
            self.assertEqual(audit["tensor_types"], {"Q8_0": 153, "F16": 153})

            bad_arch = tmp_dir / "bad_arch.gguf"
            _write_synthetic_gguf(bad_arch, arch="qwen35")
            with self.assertRaises(ValueError):
                exp.audit_gguf_adapter(bad_arch)

            bad_counts = tmp_dir / "bad_counts.gguf"
            _write_synthetic_gguf(bad_counts, q8_count=10, f16_count=10)
            with self.assertRaises(ValueError):
                exp.audit_gguf_adapter(bad_counts)

            bad_type = tmp_dir / "bad_type.gguf"
            _write_synthetic_gguf(bad_type, general_type="model")
            with self.assertRaises(ValueError):
                exp.audit_gguf_adapter(bad_type)

    def test_config_validation_and_cli_audit_only(self) -> None:
        cfg = exp.build_clairvoyance_config()
        self.assertEqual(cfg["schema"], exp.CONFIG_SCHEMA)
        self.assertEqual(len(cfg["option_token_ids"]), 52)
        self.assertEqual(cfg["option_token_ids"][0], 41)
        self.assertEqual(cfg["option_token_ids"][25], 66)
        self.assertEqual(cfg["option_token_ids"][26], 73)
        self.assertEqual(cfg["option_token_ids"][51], 98)
        self.assertAlmostEqual(cfg["temperature"], 1.4)
        self.assertAlmostEqual(cfg["temperature_vision"], 1.75)
        self.assertAlmostEqual(cfg["temperature_audio"], 1.0)

        bad_cfg = dict(cfg)
        bad_cfg["temperature"] = -0.5
        with self.assertRaises(ValueError):
            exp.validate_clairvoyance_config(bad_cfg)

        bad_bool = dict(cfg)
        bad_bool["advised_option_limit"] = True
        with self.assertRaises(ValueError):
            exp.validate_clairvoyance_config(bad_bool)

        bad_sha = dict(cfg)
        bad_sha["base_gguf_sha256"] = "not-a-sha256"
        with self.assertRaises(ValueError):
            exp.validate_clairvoyance_config(bad_sha)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            adapter_path = tmp_dir / "adapter_q8_0.gguf"
            out_dir = tmp_dir / "out"
            _write_synthetic_gguf(adapter_path)

            with self.assertRaises(SystemExit) as missing_base:
                exp.main([
                    "--audit-only",
                    "--adapter-gguf", str(adapter_path),
                    "--base-gguf", str(tmp_dir / "missing-base.gguf"),
                    "--output-dir", str(out_dir),
                ])
            self.assertNotEqual(missing_base.exception.code, 0)

            rc = exp.main([
                "--audit-only",
                "--adapter-gguf", str(adapter_path),
                "--output-dir", str(out_dir),
            ])
            self.assertEqual(rc, 0)

            cfg_json = json.loads((out_dir / "clairvoyance_config.json").read_text(encoding="utf-8"))
            manifest_json = json.loads((out_dir / "clairvoyance_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg_json["adapter_gguf_sha256"], manifest_json["adapter_sha256"])
            self.assertEqual(manifest_json["gguf_audit"]["tensor_types"], {"Q8_0": 153, "F16": 153})

    def test_golden_softmax_parity(self) -> None:
        ro = exp.softmax_readout([1002.0, 1000.0, 998.0], temperature=2.0)
        e1, e0, em1 = math.exp(1.0), 1.0, math.exp(-1.0)
        denom = e1 + e0 + em1
        self.assertEqual(ro["choice_index"], 0)
        self.assertEqual(ro["option_letter"], "A")
        self.assertAlmostEqual(ro["probabilities"][0], e1 / denom, places=12)
        self.assertAlmostEqual(ro["probabilities"][1], e0 / denom, places=12)
        self.assertAlmostEqual(ro["probabilities"][2], em1 / denom, places=12)
        expected_entropy = -(
            (e1 / denom) * math.log(e1 / denom)
            + (e0 / denom) * math.log(e0 / denom)
            + (em1 / denom) * math.log(em1 / denom)
        )
        self.assertAlmostEqual(ro["entropy"], expected_entropy, places=12)


if __name__ == "__main__":
    unittest.main()
