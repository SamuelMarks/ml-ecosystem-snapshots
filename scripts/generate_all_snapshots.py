"""Script to extract and save API snapshots for all supported frameworks."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import pydantic

from ml_ecosystem_snapshots.api import (
    extract_snapshot,
    extract_snapshot_isolated,
    write_snapshot,
)
from ml_ecosystem_snapshots.exceptions import SnapshotError

warnings.filterwarnings(
    "ignore",
    message=".*Failed to initialize NumPy.*",
    category=UserWarning,
)

_src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

all_frameworks = [
    "torch",
    "jax",
    "tensorflow",
    "keras",
    "mlx",
    "numpy",
    "cupy",
    "dask",
    "flax_nnx",
    "deepspeed",
    "chex",
    "grain",
    "optax",
    "orbax_checkpoint",
    "huggingface",
    "diffusers",
    "tokenizers",
    "triton",
    "sklearn",
    "onnxruntime",
    "pax",
    "maxtext",
    "mlir",
    "stablehlo",
    "html_dsl",
    "latex_dsl",
    "tikz",
    "nvidia_sass",
    "nvidia_ptx",
    "amd_rdna",
    "ir",
    "wgsl",
    "onnx",
    "metal",
    "numba",
    "sparse",
    "dpnp",
    "awkward",
    "pyarrow_compute",
    "bohrium",
    "wasm_simd",
    "webgl",
    "cpp_runtime",
    "array_api",
    "scipy",
    "torchvision",
    "torchaudio",
    "safetensors",
    "aten",
    "nccl",
    "flash_attention",
]


def main() -> None:
    """Generate and save API snapshots for supported ML frameworks."""
    from ml_switcheroo_types.typeclasses.outcome import Err, Ok

    from ml_ecosystem_snapshots.errors import format_snapshot_error

    os.makedirs(os.path.join("src", "ml_ecosystem_snapshots", "snapshots"), exist_ok=True)
    frameworks = sys.argv[1:] if len(sys.argv) > 1 else all_frameworks
    use_isolated = os.environ.get("ISOLATE_EXTRACTION", "0") == "1"
    has_error = False
    for fw in frameworks:
        print(f"Building snapshot for {fw}...")
        try:
            if use_isolated:
                snap_res = extract_snapshot_isolated(fw)
                if isinstance(snap_res, Err):
                    snap_res = extract_snapshot(fw)
            else:
                snap_res = extract_snapshot(fw)
            if isinstance(snap_res, Err):
                print(f"  -> Failed: {format_snapshot_error(snap_res.error)}")
                has_error = True
                continue
            write_res = write_snapshot(
                fw,
                snap_res.value,
                os.path.join("src", "ml_ecosystem_snapshots", "snapshots"),
            )
            if isinstance(write_res, Ok):
                print("  -> Saved")
            else:
                print(f"  -> Failed: {format_snapshot_error(write_res.error)}")
                has_error = True
        except (
            SnapshotError,
            ImportError,
            AttributeError,
            TypeError,
            ValueError,
            LookupError,
            OSError,
            RuntimeError,
            SyntaxError,
            subprocess.SubprocessError,
            pydantic.ValidationError,
        ) as e:
            print(f"  -> Failed: {e}")
            has_error = True

    if has_error:
        sys.exit(1)


if __name__ == "__main__":
    main()
