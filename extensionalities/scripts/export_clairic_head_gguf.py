#!/usr/bin/env python3
"""Module: Alpaca.cpp Clairic Flash companion head GGUF exporter.
File: extensionalities/scripts/export_clairic_head_gguf.py
Responsibility: Export a Clairic Flash head safetensors checkpoint
(``clair_head.safetensors`` + ``clair_head_config.json``) into standalone
FP32 and/or mixed Q8_0/FP32 GGUF files plus SHA-256 verification manifests
using the repository's own ``gguf-py`` library without requiring PyTorch.

Preserves the verified Stage 2 quantization policy and GGUF KV metadata
contract (``general.architecture = "clairic_head"``, ``clairic_head.config_json``,
``clairic_head.tensor_map_json``, 0-D scalar storage as ``[1]`` with
``pytorch_shape = []``, reversible ``ggml_ne`` orientation, and unconditional
exclusion of ``lm_head.weight``). Pure-Python policy, shape, CLI, and metadata
helpers import cleanly with Python stdlib alone; running an actual GGUF export
additionally requires ``numpy`` and ``safetensors``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
GGUF_PY_DIR = ROOT / "gguf-py"

DEFAULT_TENSOR_PREFIX = "clairic_head."
DEFAULT_SOURCE_REPO = "Cloudflare/clairic-flash"
DEFAULT_EXPECTED_BACKBONE = "Xylolabs/clairic-flash-GGUF (Qwen3.5 9B / clairic-flash)"
DEFAULT_F32_NAME = "clairic-flash-head-f32.gguf"
DEFAULT_Q8_NAME = "clairic-flash-head-q8_0.gguf"
DEFAULT_CHECKPOINT_FILE = "clair_head.safetensors"
DEFAULT_CONFIG_FILE = "clair_head_config.json"
DEFAULT_MODEL_SOURCE_FILE = "MODEL-SOURCE.json"

EXCLUDED_TENSOR_NAMES = frozenset({"lm_head.weight"})

ORIENTATION_CONVENTION = (
    "PyTorch C-contiguous [d0, d1, ..., d_{k-1}] written without byte "
    "transposition; GGUF/ggml stores ne = [d_{k-1}, ..., d1, d0]. "
    "0-D scalars stored as [1] F32 with pytorch_shape=[] recorded in metadata."
)

# Non-linear 2-D tensors in ClairicHead that must remain FP32 even though shape[-1] % 32 == 0:
# - kind_embedding.weight: nn.Embedding lookup table (10 field/list kinds x 1024).
# - digit_rows, month_rows, sign_rows: registered lexical prototype buffers (cosine readout).
NON_LINEAR_2D_KEEP_FP32: dict[str, tuple[str, str]] = {
    "kind_embedding.weight": (
        "nn.Embedding lookup table",
        "Keep FP32: discrete 10-row embedding lookup table (40 KB), not a linear projection weight.",
    ),
    "digit_rows": (
        "lexical prototype buffer",
        "Keep FP32: registered 10-row digit prototype buffer (164 KB) for lexical cosine readout.",
    ),
    "month_rows": (
        "lexical prototype buffer",
        "Keep FP32: registered 12-row month prototype buffer (197 KB) for lexical cosine readout.",
    ),
    "sign_rows": (
        "lexical prototype buffer",
        "Keep FP32: registered 2-row sign prototype buffer (33 KB) for lexical cosine readout.",
    ),
}


def ensure_gguf_py_on_path(gguf_py_dir: Path = GGUF_PY_DIR) -> Path:
    """Ensure the repository's ``gguf-py`` directory is importable on ``sys.path``.

    Accepts:
        gguf_py_dir (Path): Path to the upstream ``gguf-py`` package directory.

    Returns:
        Path: Resolved path to ``gguf-py``.

    Raises:
        FileNotFoundError: If ``gguf_py_dir`` does not exist as a directory.
    """
    resolved = gguf_py_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Repository gguf-py directory not found: {resolved}")
    path_str = str(resolved)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    return resolved


def _load_export_runtime(gguf_py_dir: Path = GGUF_PY_DIR) -> tuple[Any, Any, Any]:
    """Lazily import ``numpy``, ``safetensors.safe_open``, and repository ``gguf``.

    Accepts:
        gguf_py_dir (Path): Path to the repository's ``gguf-py`` directory.

    Returns:
        tuple[Any, Any, Any]: ``(numpy_module, safe_open_callable, gguf_module)``.

    Raises:
        ImportError: If ``numpy``, ``safetensors``, or repository ``gguf`` cannot be imported.
        FileNotFoundError: If ``gguf_py_dir`` is missing.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "numpy is required to export Clairic head GGUF checkpoints."
        ) from exc

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to read clair_head.safetensors checkpoints."
        ) from exc

    ensure_gguf_py_on_path(gguf_py_dir)
    try:
        import gguf
    except ImportError as exc:
        raise ImportError(
            f"Failed to import gguf from repository directory {gguf_py_dir}."
        ) from exc

    return np, safe_open, gguf


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hex SHA-256 digest of an in-memory byte buffer.

    Accepts:
        data (bytes): Raw byte sequence to hash.

    Returns:
        str: Lowercase 64-character hex SHA-256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute lowercase hex SHA-256 digest of a file on disk in streaming chunks.

    Accepts:
        path (Path): Path to the file to hash.
        chunk_size (int): Streaming read chunk size in bytes.

    Returns:
        str: Lowercase 64-character hex SHA-256 digest.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source_revision(
    source_dir: Path,
    explicit_revision: str | None = None,
) -> str:
    """Resolve the source checkpoint revision from CLI override or ``MODEL-SOURCE.json``.

    Accepts:
        source_dir (Path): Directory holding the source head checkpoint files.
        explicit_revision (str | None): Optional revision string supplied via CLI.

    Returns:
        str: Explicit revision when provided, else ``revision`` from
        ``<source_dir>/MODEL-SOURCE.json`` when present and non-empty, else ``"unknown"``.

    Raises:
        ValueError: If ``MODEL-SOURCE.json`` exists but is not valid JSON.
    """
    if explicit_revision is not None and explicit_revision.strip():
        return explicit_revision.strip()

    model_source_path = source_dir / DEFAULT_MODEL_SOURCE_FILE
    if model_source_path.is_file():
        try:
            payload = json.loads(model_source_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse {model_source_path} as JSON: {exc}"
            ) from exc
        if isinstance(payload, dict):
            revision = payload.get("revision")
            if isinstance(revision, str) and revision.strip():
                return revision.strip()

    return "unknown"


def resolve_gguf_py_commit(repo_root: Path = ROOT) -> str:
    """Resolve the Git commit SHA of the repository supplying ``gguf-py``.

    Accepts:
        repo_root (Path): Repository root path containing ``gguf-py``.

    Returns:
        str: 40-character Git HEAD commit SHA if available, otherwise ``"unknown"``.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    if result.returncode == 0 and commit:
        return commit
    return "unknown"


def pytorch_shape_to_gguf(pytorch_shape: Sequence[int]) -> tuple[list[int], list[int]]:
    """Map a logical PyTorch C-contiguous shape to GGUF writer shape and ggml ``ne``.

    0-D scalars (``[]``) are stored as 1-D length-1 FP32 arrays (``[1]``) in GGUF
    while retaining ``pytorch_shape = []`` in metadata for lossless reconstruction.
    Multi-dimensional C-contiguous shapes ``[d0, d1, ..., d_{k-1}]`` map without
    byte transposition to ggml column-major ``ne = [d_{k-1}, ..., d1, d0]``.

    Accepts:
        pytorch_shape (Sequence[int]): Logical PyTorch tensor shape.

    Returns:
        tuple[list[int], list[int]]: ``(gguf_writer_shape, ggml_ne)``.

    Raises:
        ValueError: If any dimension is not a positive integer.
    """
    shape_list = [int(dim) for dim in pytorch_shape]
    for dim in shape_list:
        if dim <= 0:
            raise ValueError(f"Tensor dimensions must be positive integers, got {shape_list}")

    if not shape_list:
        return [1], [1]
    return list(shape_list), list(reversed(shape_list))


def gguf_shape_to_pytorch(
    ggml_ne: Sequence[int],
    recorded_pytorch_shape: Sequence[int] | None = None,
) -> list[int]:
    """Invert a ggml ``ne`` shape back to its logical PyTorch C-contiguous shape.

    Accepts:
        ggml_ne (Sequence[int]): ggml dimension extents ``[ne0, ne1, ...]`` stored in GGUF.
        recorded_pytorch_shape (Sequence[int] | None): Optional logical ``pytorch_shape``
            recorded in ``clairic_head.tensor_map_json`` (required to distinguish 0-D
            scalars ``[]`` from 1-D length-1 vectors ``[1]``).

    Returns:
        list[int]: Reconstructed logical PyTorch shape.

    Raises:
        ValueError: If ``ggml_ne`` is empty, contains non-positive dimensions, or
            contradicts ``recorded_pytorch_shape``.
    """
    ne_list = [int(dim) for dim in ggml_ne]
    if not ne_list or any(dim <= 0 for dim in ne_list):
        raise ValueError(f"ggml_ne must be a non-empty sequence of positive integers, got {ne_list}")

    if recorded_pytorch_shape is not None:
        recorded = [int(dim) for dim in recorded_pytorch_shape]
        expected_writer_shape, expected_ne = pytorch_shape_to_gguf(recorded)
        if ne_list != expected_ne:
            raise ValueError(
                f"Inconsistent ggml_ne {ne_list} for recorded pytorch_shape {recorded} "
                f"(expected ne={expected_ne}, writer_shape={expected_writer_shape})"
            )
        return recorded

    return list(reversed(ne_list))


def manifest_path_for_gguf(gguf_path: Path) -> Path:
    """Derive the companion SHA-256 manifest path for an output GGUF file.

    Accepts:
        gguf_path (Path): Output ``.gguf`` path.

    Returns:
        Path: Manifest path ending in ``.manifest.json``.
    """
    if gguf_path.suffix == ".gguf":
        return gguf_path.with_suffix(".manifest.json")
    return Path(f"{gguf_path}.manifest.json")


def classify_tensor_q8_policy(
    orig_name: str,
    pytorch_shape: Sequence[int],
    extra_keep_fp32: set[str] | None = None,
) -> tuple[bool, str, str]:
    """Decide whether a ClairicHead tensor should be quantized to Q8_0 or kept in FP32.

    Quantizes eligible 2-D linear and multi-head attention projection weights whose
    contiguous inner dimension is divisible by 32 while retaining biases, norms,
    0-D scalars, 1-D vectors, 3-D tensors, non-multiple-of-32 2-D tensors, lookup
    embeddings, lexical prototype buffers, and explicit override names in FP32.

    Accepts:
        orig_name (str): Original PyTorch ``state_dict`` tensor name.
        pytorch_shape (Sequence[int]): Logical PyTorch tensor shape.
        extra_keep_fp32 (set[str] | None): Optional explicit override set of tensor
            names forced to remain FP32.

    Returns:
        tuple[bool, str, str]: ``(quantize_to_q8, module_role, rationale)``.
    """
    shape_list = [int(dim) for dim in pytorch_shape]
    ndim = len(shape_list)
    overrides = extra_keep_fp32 or set()

    if orig_name in overrides:
        return (
            False,
            "override_fp32",
            "Keep FP32: explicitly pinned to FP32 by sensitivity override.",
        )

    if ndim == 0:
        return (
            False,
            "scalar_gate_parameter",
            "Keep FP32: 0-D scalar gate parameter (stored as [1] in GGUF); ineligible for block quantization.",
        )

    if ndim == 1:
        if orig_name.endswith(".bias") or orig_name.endswith("_bias"):
            role = "bias_vector"
            reason = "Keep FP32: 1-D bias vector; biases remain FP32."
        elif "norm" in orig_name and orig_name.endswith(".weight"):
            role = "layernorm_weight"
            reason = "Keep FP32: 1-D LayerNorm affine scale weight; normalization parameters remain FP32."
        else:
            role = "small_1d_parameter"
            reason = "Keep FP32: small 1-D learned scale/bias parameter; remains FP32."
        return (False, role, reason)

    if ndim == 3:
        if shape_list[-1] % 32 != 0:
            reason = (
                f"Keep FP32: 3-D tensor {shape_list} with contiguous row width "
                f"{shape_list[-1]} not divisible by 32."
            )
        else:
            reason = (
                f"Keep FP32: 3-D tensor {shape_list} kept in FP32 by policy "
                "(only 2-D linear projection weights are quantized)."
            )
        return (False, "3d_slot_projection_parameter", reason)

    if ndim == 2:
        if orig_name in NON_LINEAR_2D_KEEP_FP32:
            role, reason = NON_LINEAR_2D_KEEP_FP32[orig_name]
            return (False, role, reason)

        if shape_list[-1] % 32 != 0:
            return (
                False,
                "2d_small_projection_parameter",
                f"Keep FP32: 2-D parameter {shape_list} has contiguous width "
                f"{shape_list[-1]} % 32 != 0; ineligible for Q8_0.",
            )

        if orig_name.endswith(".weight") or orig_name.endswith("_weight"):
            if "in_proj_weight" in orig_name:
                role = "mha_linear_in_proj_weight"
            elif "out_proj.weight" in orig_name:
                role = "mha_linear_out_proj_weight"
            else:
                role = "linear_weight"
            return (
                True,
                role,
                f"Quantize Q8_0: eligible 2-D linear projection weight {shape_list} "
                f"with contiguous width {shape_list[-1]} % 32 == 0.",
            )

    return (
        False,
        "other_tensor",
        f"Keep FP32: non-linear tensor of shape {shape_list}.",
    )


def build_gguf_metadata_kv(
    *,
    mode: str,
    model_name: str,
    source_repo: str,
    source_revision: str,
    checkpoint_filename: str,
    checkpoint_sha256: str,
    expected_backbone: str,
    gguf_py_commit: str,
    tensor_prefix: str,
    tensor_count: int,
    quantized_count: int,
    fp32_count: int,
    config_raw: str,
    tensor_map: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the canonical GGUF KV metadata dictionary for a Clairic head export.

    Accepts:
        mode (str): Precision mode, either ``"f32"`` or ``"q8_0"``.
        model_name (str): GGUF ``general.name`` string.
        source_repo (str): Upstream Hugging Face repository identifier.
        source_revision (str): Source checkpoint Git revision or ``"unknown"``.
        checkpoint_filename (str): Source safetensors filename.
        checkpoint_sha256 (str): Hex SHA-256 digest of the source safetensors file.
        expected_backbone (str): Companion backbone description string.
        gguf_py_commit (str): Repository Git commit SHA for ``gguf-py``.
        tensor_prefix (str): Tensor name prefix applied in the GGUF file.
        tensor_count (int): Total exported tensor count.
        quantized_count (int): Number of tensors quantized to Q8_0.
        fp32_count (int): Number of tensors stored in F32.
        config_raw (str): Verbatim ``clair_head_config.json`` text.
        tensor_map (list[dict[str, Any]]): Ordered per-tensor metadata entries.

    Returns:
        dict[str, Any]: Mapping from GGUF KV key name to typed Python value.

    Raises:
        ValueError: If ``mode`` is invalid or counts do not sum to ``tensor_count``.
    """
    if mode not in ("f32", "q8_0"):
        raise ValueError(f"Unsupported export mode: {mode!r}")
    if quantized_count + fp32_count != tensor_count:
        raise ValueError(
            f"quantized_count ({quantized_count}) + fp32_count ({fp32_count}) "
            f"!= tensor_count ({tensor_count})"
        )
    if len(tensor_map) != tensor_count:
        raise ValueError(
            f"len(tensor_map) ({len(tensor_map)}) != tensor_count ({tensor_count})"
        )

    return {
        "general.architecture": "clairic_head",
        "general.name": model_name,
        "clairic_head.precision_profile": "f32" if mode == "f32" else "mixed_q8_0_f32",
        "clairic_head.source_repo": source_repo,
        "clairic_head.source_revision": source_revision,
        "clairic_head.source_checkpoint_file": checkpoint_filename,
        "clairic_head.source_checkpoint_sha256": checkpoint_sha256,
        "clairic_head.expected_backbone": expected_backbone,
        "clairic_head.gguf_py_commit": gguf_py_commit,
        "clairic_head.tensor_prefix": tensor_prefix,
        "clairic_head.tensor_count": int(tensor_count),
        "clairic_head.quantized_tensor_count": int(quantized_count),
        "clairic_head.fp32_tensor_count": int(fp32_count),
        "clairic_head.contains_lm_head": False,
        "clairic_head.config_json": config_raw,
        "clairic_head.tensor_map_json": json.dumps(tensor_map, separators=(",", ":")),
    }


def _as_c_contiguous_f32(np_mod: Any, arr: Any) -> Any:
    """Convert an array to C-contiguous little-endian float32 without promoting 0-D scalars.

    Accepts:
        np_mod (module): Imported ``numpy`` module.
        arr (np.ndarray): Input array of float32 values (0-D or N-D).

    Returns:
        np.ndarray: C-contiguous ``<f4`` array with identical shape (preserving ``()``).
    """
    if arr.ndim == 0:
        return arr.astype("<f4", copy=False)
    return np_mod.ascontiguousarray(arr, dtype="<f4")


def load_head_tensors(
    safetensors_path: Path,
    gguf_py_dir: Path = GGUF_PY_DIR,
) -> dict[str, Any]:
    """Load FP32 head tensors from ``clair_head.safetensors`` in deterministic order.

    Unconditionally excludes ``lm_head.weight`` if present so the companion head
    GGUF never duplicates backbone vocabulary weights.

    Accepts:
        safetensors_path (Path): Path to ``clair_head.safetensors``.
        gguf_py_dir (Path): Path to repository ``gguf-py`` (passed to runtime loader).

    Returns:
        dict[str, np.ndarray]: Mapping from original PyTorch tensor name to
        C-contiguous little-endian ``np.float32`` array.

    Raises:
        FileNotFoundError: If ``safetensors_path`` does not exist.
        ValueError: If no head tensors remain after filtering or any tensor is not float32.
        ImportError: If ``numpy`` or ``safetensors`` is not installed.
    """
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {safetensors_path}")

    np, safe_open, _ = _load_export_runtime(gguf_py_dir)
    tensors: dict[str, Any] = {}
    with safe_open(str(safetensors_path), framework="numpy") as reader:
        keys = sorted(reader.keys())
        for key in keys:
            if key in EXCLUDED_TENSOR_NAMES:
                continue
            arr = reader.get_tensor(key)
            if arr.dtype != np.float32:
                raise ValueError(
                    f"Expected float32 tensor for {key!r}, got {arr.dtype}"
                )
            tensors[key] = _as_c_contiguous_f32(np, arr)

    if not tensors:
        raise ValueError(f"No exportable FP32 head tensors found in {safetensors_path}")
    return tensors


def export_single_gguf(
    *,
    out_path: Path,
    manifest_path: Path,
    tensors: dict[str, Any],
    config_raw: str,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    mode: str,
    tensor_prefix: str = DEFAULT_TENSOR_PREFIX,
    source_repo: str = DEFAULT_SOURCE_REPO,
    source_revision: str = "unknown",
    expected_backbone: str = DEFAULT_EXPECTED_BACKBONE,
    gguf_py_dir: Path = GGUF_PY_DIR,
    gguf_py_commit: str = "unknown",
    extra_keep_fp32: set[str] | None = None,
    prewrite_digests_path: Path | None = None,
) -> dict[str, Any]:
    """Write an FP32 or mixed Q8_0/FP32 standalone Clairic head GGUF and manifest.

    Accepts:
        out_path (Path): Destination ``.gguf`` path.
        manifest_path (Path): Destination ``.manifest.json`` path.
        tensors (dict[str, np.ndarray]): Original FP32 tensors keyed by state_dict name.
        config_raw (str): Verbatim string contents of ``clair_head_config.json``.
        checkpoint_path (Path): Source ``clair_head.safetensors`` path for provenance.
        checkpoint_sha256 (str): Hex SHA-256 digest of ``clair_head.safetensors``.
        mode (str): Either ``"f32"`` or ``"q8_0"``.
        tensor_prefix (str): Prefix prepended to each tensor name inside the GGUF.
        source_repo (str): Source Hugging Face repository identifier.
        source_revision (str): Source checkpoint revision string.
        expected_backbone (str): Companion backbone descriptor recorded in KV metadata.
        gguf_py_dir (Path): Repository ``gguf-py`` directory used for writing.
        gguf_py_commit (str): Repository Git commit SHA for ``gguf-py``.
        extra_keep_fp32 (set[str] | None): Optional tensor names forced to FP32 in ``q8_0`` mode.
        prewrite_digests_path (Path | None): Optional output path for pre-write tensor digests.

    Returns:
        dict[str, Any]: Full manifest dictionary written to ``manifest_path``.

    Raises:
        ValueError: If ``mode`` is invalid, tensors are empty, or Q8_0 packing fails validation.
        ImportError: If ``numpy``, ``safetensors``, or repository ``gguf`` is unavailable.
    """
    if mode not in ("f32", "q8_0"):
        raise ValueError(f"Unsupported export mode: {mode!r}")
    if not tensors:
        raise ValueError("Cannot export GGUF with zero tensors.")

    np, _, gguf = _load_export_runtime(gguf_py_dir)
    GGMLQuantizationType = gguf.GGMLQuantizationType
    GGUFWriter = gguf.GGUFWriter

    overrides = set(extra_keep_fp32 or set())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    writer = GGUFWriter(str(out_path), arch="clairic_head", use_temp_file=False)

    tensor_map: list[dict[str, Any]] = []
    prewrite_records: dict[str, dict[str, Any]] = {}

    total_orig_f32_bytes = 0
    quantized_orig_f32_bytes = 0
    retained_fp32_bytes = 0
    total_stored_payload_bytes = 0
    quantized_stored_bytes = 0
    quantized_count = 0
    fp32_count = 0

    staged_tensors: list[tuple[str, Any, Any]] = []
    tensor_count = len(tensors)

    for orig_name, raw_arr in tensors.items():
        if orig_name in EXCLUDED_TENSOR_NAMES:
            raise ValueError(f"Excluded tensor {orig_name!r} must not be passed to export_single_gguf")

        arr = _as_c_contiguous_f32(np, raw_arr)
        gguf_name = f"{tensor_prefix}{orig_name}"
        pytorch_shape = [int(dim) for dim in arr.shape]
        gguf_writer_shape, ggml_ne = pytorch_shape_to_gguf(pytorch_shape)
        orig_raw = arr.tobytes(order="C")
        orig_sha = sha256_bytes(orig_raw)
        orig_nbytes = len(orig_raw)
        total_orig_f32_bytes += orig_nbytes

        arr_for_gguf = arr.reshape(1) if arr.ndim == 0 else arr

        if mode == "f32":
            do_quant = False
            role = "fp32_control"
            rationale = (
                f"FP32 control export: all {tensor_count} tensors stored losslessly as GGML_TYPE_F32."
            )
        else:
            do_quant, role, rationale = classify_tensor_q8_policy(
                orig_name, pytorch_shape, overrides
            )

        if do_quant:
            if arr_for_gguf.ndim != 2 or arr_for_gguf.shape[-1] % 32 != 0:
                raise ValueError(
                    f"Ineligible tensor selected for Q8_0: {orig_name} {arr_for_gguf.shape}"
                )
            q_arr = gguf.quants.quantize(arr_for_gguf, GGMLQuantizationType.Q8_0)
            q_arr = np.ascontiguousarray(q_arr, dtype=np.uint8)
            expected_nbytes = (arr_for_gguf.size // 32) * 34
            if q_arr.nbytes != expected_nbytes:
                raise ValueError(
                    f"Q8_0 byte size mismatch for {orig_name}: {q_arr.nbytes} != {expected_nbytes}"
                )
            stored_raw = q_arr.tobytes(order="C")
            stored_sha = sha256_bytes(stored_raw)
            stored_dtype = GGMLQuantizationType.Q8_0
            stored_dtype_name = "Q8_0"
            staged_tensors.append((gguf_name, q_arr, stored_dtype))
            quantized_orig_f32_bytes += orig_nbytes
            quantized_stored_bytes += len(stored_raw)
            total_stored_payload_bytes += len(stored_raw)
            quantized_count += 1
            num_blocks = arr_for_gguf.size // 32
        else:
            stored_raw = arr_for_gguf.tobytes(order="C")
            stored_sha = sha256_bytes(stored_raw)
            if stored_sha != orig_sha:
                raise ValueError(f"FP32 byte mismatch for {orig_name}")
            stored_dtype = GGMLQuantizationType.F32
            stored_dtype_name = "F32"
            staged_tensors.append((gguf_name, arr_for_gguf, stored_dtype))
            retained_fp32_bytes += orig_nbytes
            total_stored_payload_bytes += len(stored_raw)
            fp32_count += 1
            num_blocks = 0

        entry = {
            "gguf_name": gguf_name,
            "orig_name": orig_name,
            "pytorch_shape": pytorch_shape,
            "gguf_writer_shape": gguf_writer_shape,
            "ggml_ne": ggml_ne,
            "numel": int(arr.size),
            "orig_fp32_nbytes": orig_nbytes,
            "orig_fp32_sha256": orig_sha,
            "stored_dtype": stored_dtype_name,
            "stored_dtype_id": int(stored_dtype.value),
            "stored_nbytes": len(stored_raw),
            "stored_sha256": stored_sha,
            "quantized": do_quant,
            "q8_blocks": num_blocks,
            "module_role": role,
            "dtype_rationale": rationale,
        }
        tensor_map.append(entry)

        if prewrite_digests_path is not None:
            prewrite_records[gguf_name] = {
                "orig_name": orig_name,
                "pytorch_shape": pytorch_shape,
                "ggml_ne": ggml_ne,
                "stored_dtype": stored_dtype_name,
                "stored_dtype_id": int(stored_dtype.value),
                "stored_nbytes": len(stored_raw),
                "stored_sha256": stored_sha,
                "orig_fp32_sha256": orig_sha,
                "quantized": do_quant,
                "q8_blocks": num_blocks,
            }

    model_name = out_path.stem if out_path.suffix == ".gguf" else out_path.name
    kv = build_gguf_metadata_kv(
        mode=mode,
        model_name=model_name,
        source_repo=source_repo,
        source_revision=source_revision,
        checkpoint_filename=checkpoint_path.name,
        checkpoint_sha256=checkpoint_sha256,
        expected_backbone=expected_backbone,
        gguf_py_commit=gguf_py_commit,
        tensor_prefix=tensor_prefix,
        tensor_count=tensor_count,
        quantized_count=quantized_count,
        fp32_count=fp32_count,
        config_raw=config_raw,
        tensor_map=tensor_map,
    )

    writer.add_name(kv["general.name"])
    writer.add_string("clairic_head.precision_profile", kv["clairic_head.precision_profile"])
    writer.add_string("clairic_head.source_repo", kv["clairic_head.source_repo"])
    writer.add_string("clairic_head.source_revision", kv["clairic_head.source_revision"])
    writer.add_string("clairic_head.source_checkpoint_file", kv["clairic_head.source_checkpoint_file"])
    writer.add_string("clairic_head.source_checkpoint_sha256", kv["clairic_head.source_checkpoint_sha256"])
    writer.add_string("clairic_head.expected_backbone", kv["clairic_head.expected_backbone"])
    writer.add_string("clairic_head.gguf_py_commit", kv["clairic_head.gguf_py_commit"])
    writer.add_string("clairic_head.tensor_prefix", kv["clairic_head.tensor_prefix"])
    writer.add_uint32("clairic_head.tensor_count", kv["clairic_head.tensor_count"])
    writer.add_uint32("clairic_head.quantized_tensor_count", kv["clairic_head.quantized_tensor_count"])
    writer.add_uint32("clairic_head.fp32_tensor_count", kv["clairic_head.fp32_tensor_count"])
    writer.add_bool("clairic_head.contains_lm_head", kv["clairic_head.contains_lm_head"])
    writer.add_string("clairic_head.config_json", kv["clairic_head.config_json"])
    writer.add_string("clairic_head.tensor_map_json", kv["clairic_head.tensor_map_json"])

    for gguf_name, arr_out, raw_dtype in staged_tensors:
        writer.add_tensor(gguf_name, arr_out, raw_dtype=raw_dtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    gguf_file_size = out_path.stat().st_size
    gguf_file_sha256 = sha256_file(out_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    manifest = {
        "schema_version": "clairic_head_gguf_manifest/v1",
        "created_at": now_iso,
        "mode": mode,
        "gguf_path": str(out_path),
        "gguf_size_bytes": gguf_file_size,
        "gguf_sha256": gguf_file_sha256,
        "source": {
            "repo": source_repo,
            "revision": source_revision,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "expected_backbone": expected_backbone,
            "gguf_py_dir": str(gguf_py_dir.resolve()),
            "gguf_py_commit": gguf_py_commit,
            "contains_lm_head": False,
        },
        "tensor_prefix": tensor_prefix,
        "orientation_convention": ORIENTATION_CONVENTION,
        "summary": {
            "tensor_count": tensor_count,
            "quantized_tensor_count": quantized_count,
            "fp32_tensor_count": fp32_count,
            "total_orig_fp32_param_bytes": total_orig_f32_bytes,
            "quantized_orig_fp32_param_bytes": quantized_orig_f32_bytes,
            "retained_fp32_param_bytes": retained_fp32_bytes,
            "fraction_param_bytes_quantized": (
                quantized_orig_f32_bytes / total_orig_f32_bytes
            ),
            "total_stored_payload_bytes": total_stored_payload_bytes,
            "quantized_stored_payload_bytes": quantized_stored_bytes,
            "compression_ratio_vs_fp32_payload": (
                total_orig_f32_bytes / total_stored_payload_bytes
            ),
        },
        "extra_keep_fp32_overrides": sorted(overrides),
        "tensors": tensor_map,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if prewrite_digests_path is not None:
        prewrite_digests_path.parent.mkdir(parents=True, exist_ok=True)
        prewrite_payload = {
            "schema_version": "clairic_head_prewrite_q8_digests/v1",
            "created_at": now_iso,
            "gguf_path": str(out_path),
            "gguf_sha256": gguf_file_sha256,
            "tensor_count": len(prewrite_records),
            "quantized_tensor_count": quantized_count,
            "fp32_tensor_count": fp32_count,
            "tensors": prewrite_records,
        }
        prewrite_digests_path.write_text(
            json.dumps(prewrite_payload, indent=2) + "\n", encoding="utf-8"
        )

    return manifest


def export_from_source_dir(
    *,
    source_dir: Path,
    output_dir: Path,
    quant: str = "both",
    prefix: str = DEFAULT_TENSOR_PREFIX,
    source_repo: str = DEFAULT_SOURCE_REPO,
    source_revision: str | None = None,
    expected_backbone: str = DEFAULT_EXPECTED_BACKBONE,
    f32_name: str = DEFAULT_F32_NAME,
    q8_name: str = DEFAULT_Q8_NAME,
    write_prewrite_digests: bool = False,
    keep_fp32: Sequence[str] = (),
    gguf_py_dir: Path = GGUF_PY_DIR,
) -> dict[str, dict[str, Any]]:
    """Export requested FP32 and/or mixed Q8_0 Clairic head GGUFs from a source directory.

    Accepts:
        source_dir (Path): Directory containing ``clair_head.safetensors`` and
            ``clair_head_config.json`` (plus optional ``MODEL-SOURCE.json``).
        output_dir (Path): Destination directory for GGUF files and manifests.
        quant (str): One of ``"f32"``, ``"q8_0"``, or ``"both"``.
        prefix (str): GGUF tensor name prefix (default ``"clairic_head."``).
        source_repo (str): Source repository identifier recorded in metadata.
        source_revision (str | None): Explicit revision override, or auto-read from
            ``MODEL-SOURCE.json`` with ``"unknown"`` fallback.
        expected_backbone (str): Companion backbone string recorded in metadata.
        f32_name (str): Filename for the FP32 GGUF output.
        q8_name (str): Filename for the mixed Q8_0/FP32 GGUF output.
        write_prewrite_digests (bool): When True, also emit ``prewrite_q8_digests.json``
            for the ``q8_0`` export.
        keep_fp32 (Sequence[str]): Optional original tensor names pinned to FP32 in ``q8_0`` mode.
        gguf_py_dir (Path): Repository ``gguf-py`` directory.

    Returns:
        dict[str, dict[str, Any]]: Manifest dictionaries keyed by exported mode
        (``"f32"`` and/or ``"q8_0"``).

    Raises:
        FileNotFoundError: If required source checkpoint or config files are missing.
        ValueError: If ``quant`` is invalid or ``clair_head_config.json`` is not valid JSON.
        ImportError: If ``numpy`` or ``safetensors`` is unavailable.
    """
    if quant not in ("f32", "q8_0", "both"):
        raise ValueError(f"Unsupported --quant value: {quant!r} (expected f32, q8_0, or both)")

    safetensors_path = source_dir / DEFAULT_CHECKPOINT_FILE
    config_path = source_dir / DEFAULT_CONFIG_FILE
    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint file: {safetensors_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    config_raw = config_path.read_text(encoding="utf-8")
    try:
        json.loads(config_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc

    resolved_revision = resolve_source_revision(source_dir, source_revision)
    gguf_py_commit = resolve_gguf_py_commit(ROOT)
    checkpoint_sha256 = sha256_file(safetensors_path)
    tensors = load_head_tensors(safetensors_path, gguf_py_dir=gguf_py_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    if quant in ("f32", "both"):
        f32_path = output_dir / f32_name
        results["f32"] = export_single_gguf(
            out_path=f32_path,
            manifest_path=manifest_path_for_gguf(f32_path),
            tensors=tensors,
            config_raw=config_raw,
            checkpoint_path=safetensors_path,
            checkpoint_sha256=checkpoint_sha256,
            mode="f32",
            tensor_prefix=prefix,
            source_repo=source_repo,
            source_revision=resolved_revision,
            expected_backbone=expected_backbone,
            gguf_py_dir=gguf_py_dir,
            gguf_py_commit=gguf_py_commit,
            extra_keep_fp32=set(),
            prewrite_digests_path=None,
        )

    if quant in ("q8_0", "both"):
        q8_path = output_dir / q8_name
        prewrite_path = (
            output_dir / "prewrite_q8_digests.json" if write_prewrite_digests else None
        )
        results["q8_0"] = export_single_gguf(
            out_path=q8_path,
            manifest_path=manifest_path_for_gguf(q8_path),
            tensors=tensors,
            config_raw=config_raw,
            checkpoint_path=safetensors_path,
            checkpoint_sha256=checkpoint_sha256,
            mode="q8_0",
            tensor_prefix=prefix,
            source_repo=source_repo,
            source_revision=resolved_revision,
            expected_backbone=expected_backbone,
            gguf_py_dir=gguf_py_dir,
            gguf_py_commit=gguf_py_commit,
            extra_keep_fp32=set(keep_fp32),
            prewrite_digests_path=prewrite_path,
        )

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for exporting Clairic Flash head GGUFs.

    Accepts no parameters.

    Returns:
        argparse.ArgumentParser: Configured parser supporting all export flags.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Export a Clairic Flash head checkpoint (clair_head.safetensors + "
            "clair_head_config.json) to standalone FP32 and/or mixed Q8_0 GGUFs."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing clair_head.safetensors and clair_head_config.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for GGUF files and SHA-256 manifests.",
    )
    parser.add_argument(
        "--quant",
        choices=("f32", "q8_0", "both"),
        default="both",
        help="Export precision profile(s): f32, q8_0, or both (default: both).",
    )
    parser.add_argument(
        "--prefix",
        default=DEFAULT_TENSOR_PREFIX,
        help=f"Tensor name prefix stored in GGUF (default: {DEFAULT_TENSOR_PREFIX!r}).",
    )
    parser.add_argument(
        "--source-repo",
        default=DEFAULT_SOURCE_REPO,
        help=f"Source repository identifier recorded in metadata (default: {DEFAULT_SOURCE_REPO!r}).",
    )
    parser.add_argument(
        "--source-revision",
        default=None,
        help=(
            "Source checkpoint revision. When omitted, reads 'revision' from "
            "MODEL-SOURCE.json in --source-dir if present, else 'unknown'."
        ),
    )
    parser.add_argument(
        "--expected-backbone",
        default=DEFAULT_EXPECTED_BACKBONE,
        help=f"Companion backbone descriptor (default: {DEFAULT_EXPECTED_BACKBONE!r}).",
    )
    parser.add_argument(
        "--f32-name",
        default=DEFAULT_F32_NAME,
        help=f"Output filename for FP32 GGUF (default: {DEFAULT_F32_NAME!r}).",
    )
    parser.add_argument(
        "--q8-name",
        default=DEFAULT_Q8_NAME,
        help=f"Output filename for mixed Q8_0 GGUF (default: {DEFAULT_Q8_NAME!r}).",
    )
    parser.add_argument(
        "--write-prewrite-digests",
        action="store_true",
        default=False,
        help="Also emit prewrite_q8_digests.json for Q8_0 storage auditability.",
    )
    parser.add_argument(
        "--keep-fp32",
        action="append",
        default=[],
        help="Optional original tensor name(s) to force into FP32 in the Q8_0 export.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Clairic Flash head GGUF exporter.

    Accepts:
        argv (Sequence[str] | None): Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: Parsed CLI options.

    Raises:
        SystemExit: If required arguments are missing or invalid.
    """
    return build_arg_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Clairic Flash head GGUF exporter CLI and report verified digests.

    Accepts:
        argv (Sequence[str] | None): Optional argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        int: Exit status ``0`` on success.

    Raises:
        SystemExit: On invalid CLI arguments or missing source files/dependencies.
    """
    args = parse_args(argv)
    manifests = export_from_source_dir(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        quant=args.quant,
        prefix=args.prefix,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        expected_backbone=args.expected_backbone,
        f32_name=args.f32_name,
        q8_name=args.q8_name,
        write_prewrite_digests=args.write_prewrite_digests,
        keep_fp32=args.keep_fp32,
    )

    if "f32" in manifests:
        m_f32 = manifests["f32"]
        f32_path = Path(m_f32["gguf_path"])
        print(
            f"[FP32] wrote {f32_path.name}: tensors={m_f32['summary']['tensor_count']}, "
            f"size={m_f32['gguf_size_bytes']} bytes, sha256={m_f32['gguf_sha256']}"
        )

    if "q8_0" in manifests:
        m_q8 = manifests["q8_0"]
        q8_path = Path(m_q8["gguf_path"])
        summary = m_q8["summary"]
        print(
            f"[Q8_0] wrote {q8_path.name}: size={m_q8['gguf_size_bytes']} bytes, "
            f"sha256={m_q8['gguf_sha256']}"
        )
        print(
            f"[Q8_0] quantized {summary['quantized_tensor_count']}/{summary['tensor_count']} tensors "
            f"({summary['quantized_orig_fp32_param_bytes']}/{summary['total_orig_fp32_param_bytes']} bytes = "
            f"{summary['fraction_param_bytes_quantized'] * 100:.4f}%), "
            f"payload compression={summary['compression_ratio_vs_fp32_payload']:.3f}x"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
