#!/usr/bin/env python3
"""Export and audit a Clairvoyance-2b A1 LoRA GGUF and companion config.

File: extensionalities/scripts/export_clairvoyance_2b_gguf.py
Responsibility: Audit an exported adapter_q8_0.gguf using Python stdlib only
(--audit-only, no PyTorch), or delegate PEFT-to-GGUF conversion to upstream
convert_lora_to_gguf.py (--outtype q8_0), verify GGUF metadata and tensor type
counts (153 Q8_0 + 153 F16, general.architecture == lfm3), and emit
clairvoyance_config.json plus a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

CONFIG_SCHEMA = "alpacacpp.clairvoyance-2b/v1"
MANIFEST_SCHEMA = "alpacacpp.clairvoyance-2b-manifest/v1"
PROMPT_TEMPLATE_VERSION = "lfm3-vl-a1-v1"
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
OPTION_TOKEN_IDS = list(range(41, 67)) + list(range(73, 99))

DEFAULT_TEMPERATURE_TEXT = 1.4
DEFAULT_TEMPERATURE_VISION = 1.75
DEFAULT_TEMPERATURE_AUDIO = 1.0

EXPECTED_ARCH = "lfm3"
EXPECTED_Q8_TENSORS = 153
EXPECTED_F16_TENSORS = 153

GGUF_MAGIC = b"GGUF"
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}

_SCALAR_FMTS = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _read_gguf_string(stream) -> str:
    length = struct.unpack("<Q", _read_exact(stream, 8))[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _read_gguf_value(stream, vtype: int) -> Any:
    if vtype in _SCALAR_FMTS:
        fmt = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(stream)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        if elem_type in _SCALAR_FMTS:
            elem_size = struct.calcsize(_SCALAR_FMTS[elem_type])
            # Skip large numeric arrays without allocating huge Python lists.
            if count > 256:
                stream.seek(count * elem_size, 1)
                return f"<array len={count}>"
            return [_read_gguf_value(stream, elem_type) for _ in range(count)]
        if count > 4096:
            for _ in range(count):
                _read_gguf_value(stream, elem_type)
            return f"<array len={count}>"
        return [_read_gguf_value(stream, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def read_gguf_header(path: Path) -> dict[str, Any]:
    """Parse GGUF header metadata and tensor type counts without external libraries."""
    with path.open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(stream)
            vtype = struct.unpack("<I", _read_exact(stream, 4))[0]
            metadata[key] = _read_gguf_value(stream, vtype)

        tensor_types: dict[str, int] = {}
        for _ in range(tensor_count):
            _read_gguf_string(stream)
            n_dims = struct.unpack("<I", _read_exact(stream, 4))[0]
            if n_dims > 16:
                raise ValueError(f"Unreasonable GGUF tensor rank n_dims={n_dims}")
            _read_exact(stream, 8 * n_dims)
            ggml_type, _offset = struct.unpack("<IQ", _read_exact(stream, 12))
            type_name = GGML_TYPE_NAMES.get(ggml_type, f"TYPE_{ggml_type}")
            tensor_types[type_name] = tensor_types.get(type_name, 0) + 1

    return {
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": {
            key: metadata[key]
            for key in (
                "general.architecture",
                "general.type",
                "adapter.type",
                "adapter.lora.alpha",
            )
            if key in metadata
        },
        "tensor_types": tensor_types,
    }


def audit_gguf_adapter(
    path: Path,
    *,
    expected_arch: str = EXPECTED_ARCH,
    expected_q8: int | None = EXPECTED_Q8_TENSORS,
    expected_f16: int | None = EXPECTED_F16_TENSORS,
) -> dict[str, Any]:
    """Audit GGUF metadata and tensor dtype split for a Clairvoyance-2b LoRA adapter."""
    audit = read_gguf_header(path)
    meta = audit["metadata"]
    if meta.get("general.architecture") != expected_arch:
        raise ValueError(
            f"Expected general.architecture={expected_arch!r}, got {meta.get('general.architecture')!r}"
        )
    if meta.get("general.type") != "adapter":
        raise ValueError(f"Expected general.type='adapter', got {meta.get('general.type')!r}")
    if meta.get("adapter.type") != "lora":
        raise ValueError(f"Expected adapter.type='lora', got {meta.get('adapter.type')!r}")

    ttypes = audit["tensor_types"]
    if expected_q8 is not None and ttypes.get("Q8_0", 0) != expected_q8:
        raise ValueError(f"Expected {expected_q8} Q8_0 tensors, got {ttypes.get('Q8_0', 0)}")
    if expected_f16 is not None and ttypes.get("F16", 0) != expected_f16:
        raise ValueError(f"Expected {expected_f16} F16 tensors, got {ttypes.get('F16', 0)}")
    return audit


def build_clairvoyance_config(
    *,
    model_id: str = "sumergoconicio/Clairvoyance-2b",
    base_gguf_sha256: str = "",
    adapter_gguf_sha256: str = "",
    temperature: float = DEFAULT_TEMPERATURE_TEXT,
    temperature_vision: float = DEFAULT_TEMPERATURE_VISION,
    temperature_audio: float = DEFAULT_TEMPERATURE_AUDIO,
) -> dict[str, Any]:
    """Construct a validated clairvoyance_config.json object."""
    cfg = {
        "schema": CONFIG_SCHEMA,
        "model_id": model_id,
        "base_gguf_sha256": base_gguf_sha256,
        "adapter_gguf_sha256": adapter_gguf_sha256,
        "option_letters": OPTION_LETTERS,
        "hard_option_limit": 52,
        "advised_option_limit": 32,
        "option_token_ids": list(OPTION_TOKEN_IDS),
        "temperature": float(temperature),
        "temperature_vision": float(temperature_vision),
        "temperature_audio": float(temperature_audio),
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
    }
    validate_clairvoyance_config(cfg)
    return cfg


def _is_valid_sha256_or_empty(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    if val == "":
        return True
    return len(val) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def validate_clairvoyance_config(cfg: dict[str, Any]) -> None:
    """Validate clairvoyance_config.json invariants matching the C++ runtime."""
    if cfg.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"Invalid config schema: {cfg.get('schema')!r}")
    if cfg.get("option_letters") != OPTION_LETTERS:
        raise ValueError("option_letters must equal exact 52-letter A-Z a-z sequence")
    if isinstance(cfg.get("hard_option_limit"), bool) or cfg.get("hard_option_limit") != 52:
        raise ValueError("hard_option_limit must be 52")
    advised = cfg.get("advised_option_limit")
    if isinstance(advised, bool) or not isinstance(advised, int) or not (2 <= advised <= 52):
        raise ValueError("advised_option_limit must be an integer in [2, 52]")
    token_ids = cfg.get("option_token_ids")
    if not isinstance(token_ids, list) or len(token_ids) != 52:
        raise ValueError("option_token_ids must contain 52 integers")
    if any(isinstance(x, bool) or not isinstance(x, int) or not (0 <= x <= 0x7FFFFFFF) for x in token_ids):
        raise ValueError("option_token_ids must contain 52 non-negative int32 values")
    if len(set(token_ids)) != 52:
        raise ValueError("option_token_ids must contain 52 unique token IDs")
    for field in ("temperature", "temperature_vision", "temperature_audio"):
        val = cfg.get(field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{field} must be finite and > 0")
    if not _is_valid_sha256_or_empty(cfg.get("base_gguf_sha256", "")):
        raise ValueError("base_gguf_sha256 must be empty or 64 hex characters")
    if not _is_valid_sha256_or_empty(cfg.get("adapter_gguf_sha256", "")):
        raise ValueError("adapter_gguf_sha256 must be empty or 64 hex characters")
    if cfg.get("prompt_template_version") != PROMPT_TEMPLATE_VERSION:
        raise ValueError(f"Unsupported prompt_template_version: {cfg.get('prompt_template_version')!r}")


def softmax_readout(logits: list[float], temperature: float) -> dict[str, Any]:
    """Reference double-precision calibrated softmax readout matching C++ compute_readout."""
    if len(logits) < 2 or len(logits) > 52:
        raise ValueError("logits length must be in [2, 52]")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and > 0")
    scaled = [float(z) / float(temperature) for z in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    probs = [e / total for e in exps]
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    return {
        "choice_index": best_idx,
        "option_letter": OPTION_LETTERS[best_idx],
        "probabilities": probs,
        "confidence": probs[best_idx],
        "entropy": max(0.0, entropy),
        "temperature": float(temperature),
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, help="PEFT LoRA adapter directory (required unless --audit-only)")
    parser.add_argument("--base-dir", type=Path, help="Hugging Face base model directory for convert_lora_to_gguf.py")
    parser.add_argument("--adapter-gguf", type=Path, help="Existing adapter_q8_0.gguf path for --audit-only")
    parser.add_argument("--base-gguf", type=Path, help="Optional base GGUF path to record base_gguf_sha256")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for outputs and config/manifest JSON")
    parser.add_argument("--outtype", default="q8_0", choices=("q8_0", "f16", "f32"), help="GGUF adapter output type")
    parser.add_argument("--converter", type=Path, default=repo_root / "convert_lora_to_gguf.py", help="Path to convert_lora_to_gguf.py")
    parser.add_argument("--python", dest="python_bin", default=sys.executable, help="Python executable for converter")
    parser.add_argument("--model-id", default="sumergoconicio/Clairvoyance-2b", help="Model ID for clairvoyance_config.json")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE_TEXT, help="Text calibration temperature")
    parser.add_argument("--temperature-vision", type=float, default=DEFAULT_TEMPERATURE_VISION, help="Vision/video calibration temperature")
    parser.add_argument("--temperature-audio", type=float, default=DEFAULT_TEMPERATURE_AUDIO, help="Audio calibration temperature")
    parser.add_argument("--audit-only", action="store_true", help="Audit an existing GGUF adapter without running conversion")
    parser.add_argument("--skip-tensor-count-check", action="store_true", help="Skip strict 153 Q8_0 + 153 F16 tensor count check")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    converter_cmd: list[str] = []

    if args.audit_only:
        if args.adapter_gguf is None or not args.adapter_gguf.is_file():
            parser.error("--audit-only requires --adapter-gguf pointing to an existing file")
        gguf_path = args.adapter_gguf.resolve()
    else:
        if args.adapter_dir is None or args.base_dir is None:
            parser.error("--adapter-dir and --base-dir are required unless --audit-only is set")
        if not args.converter.is_file():
            raise FileNotFoundError(f"Converter script not found: {args.converter}")
        gguf_path = (args.output_dir / f"adapter_{args.outtype}.gguf").resolve()
        converter_cmd = [
            args.python_bin,
            "-B",
            str(args.converter.resolve()),
            "--base",
            str(args.base_dir.resolve()),
            "--outfile",
            str(gguf_path),
            "--outtype",
            args.outtype,
            "--no-lazy",
            str(args.adapter_dir.resolve()),
        ]
        subprocess.run(converter_cmd, check=True)

    if args.base_gguf is not None and not args.base_gguf.is_file():
        parser.error(f"--base-gguf file not found: {args.base_gguf}")

    exp_q8 = None if (args.skip_tensor_count_check or args.outtype != "q8_0") else EXPECTED_Q8_TENSORS
    exp_f16 = None if (args.skip_tensor_count_check or args.outtype != "q8_0") else EXPECTED_F16_TENSORS
    audit = audit_gguf_adapter(gguf_path, expected_q8=exp_q8, expected_f16=exp_f16)

    adapter_sha = sha256_file(gguf_path)
    base_sha = sha256_file(args.base_gguf) if args.base_gguf is not None else ""

    cfg = build_clairvoyance_config(
        model_id=args.model_id,
        base_gguf_sha256=base_sha,
        adapter_gguf_sha256=adapter_sha,
        temperature=args.temperature,
        temperature_vision=args.temperature_vision,
        temperature_audio=args.temperature_audio,
    )
    cfg_path = args.output_dir / "clairvoyance_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "adapter_gguf": str(gguf_path),
        "adapter_bytes": gguf_path.stat().st_size,
        "adapter_sha256": adapter_sha,
        "base_gguf": str(args.base_gguf.resolve()) if args.base_gguf else "",
        "base_gguf_sha256": base_sha,
        "config_path": str(cfg_path.resolve()),
        "config_sha256": sha256_file(cfg_path),
        "gguf_audit": audit,
        "converter_command": converter_cmd,
    }
    manifest_path = args.output_dir / "clairvoyance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "ok",
        "adapter_gguf": str(gguf_path),
        "adapter_sha256": adapter_sha,
        "config_path": str(cfg_path),
        "manifest_path": str(manifest_path),
        "tensor_types": audit["tensor_types"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
