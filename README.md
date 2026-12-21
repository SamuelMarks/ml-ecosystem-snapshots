ml-ecosystem-snapshots
======================

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/ml-ecosystem-snapshots/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/ml-ecosystem-snapshots/actions/workflows/ci.yml)
[![Test Coverage](https://img.shields.io/badge/test%20coverage-100%25-brightgreen.svg)]()
[![Docs](https://img.shields.io/badge/docs-100%25-brightgreen.svg)]()

**ML Ecosystem Snapshots** is a core component of the **ml-switcheroo** ecosystem. It is a toolset designed to statically extract and formalize API signatures, compiler intermediate representations (IR), and hardware instruction set architectures (ISAs) into stable, serializable `GhostRef` schemas (as defined in `ml_switcheroo_types`).

By deeply introspecting libraries like PyTorch, JAX, TensorFlow, Keras, MLX, Triton, Core MLIR, StableHLO, NVIDIA SASS/PTX, and AMD RDNA without requiring heavy GPU drivers or native dependencies in downstream tools, this project acts as the foundational **"Ghost Mode"** layer for ML synthesis tools, compiler backends, and agentic anti-hallucination engines.

---

## 📖 Why Does This Exist?

Machine Learning frameworks frequently utilize heavy GPU-bound libraries, complex C/C++ extensions, and dynamic metaprogramming. If you are building tools to analyze, compile, or transpile ML code, installing every ML framework into your runtime environment is prohibitive—especially for lightweight environments like WebAssembly (WASM), CI/CD pipelines, or edge devices.

`ml-ecosystem-snapshots` decouples **API discovery** from **API execution**. It allows you to:
1. Extract robust metadata (signatures, docstrings, type hints, overloads, return types, instruction scheduling) from installed ML frameworks and compiler ODS definitions into standard JSON snapshots.
2. Ship those lightweight JSON snapshots to zero-dependency downstream tools.
3. Ground Large Language Models (LLMs), transpilers, and IDEs against hallucinations via an in-memory Grounding SDK and a live Model Context Protocol (MCP) server.
4. Export schemas to Type Stubs (`.pyi`), Pydantic V2 models, JSON Schemas, OpenAPI, Protobuf v3, C++ headers, TypeScript interfaces, and optimized LLM prompt contexts.

---

## ✨ Core Features

- **Multi-Domain Introspection**: Natively introspects Python ML frameworks, compiled C-extensions, LLVM TableGen ODS dialects (Core MLIR, StableHLO), GPU assembly ISAs (NVIDIA SASS, NVIDIA PTX, AMD RDNA/CDNA), and declarative domain DSLs (HTML, LaTeX, TikZ).
- **Deep Static & Runtime Analysis**: Cascades through AST parsers (`cdd-python`), static typing analyzers (`griffe`), and runtime reflection (`inspect`), with fallback C-extension docstring regex parsers and AST keyword access analysis (`KwargAccessVisitor`).
- **Subprocess Isolation Engine**: Isolates framework extractions in clean child subprocesses, avoiding CUDA/Metal driver initializations, C++ symbol collisions, and memory leaks.
- **Anti-Hallucination Grounding SDK**: In-memory `GroundingEngine` with Levenshtein fuzzy distance matching, cross-framework argument translation (e.g. PyTorch `dim` vs. NumPy `axis`), and SSA operand/attribute verification.
- **Model Context Protocol (MCP) Server**: Full JSON-RPC 2.0 tool server exposing real-time signature lookups, keyword hallucination validation, anti-pattern diagnostics, and assembly checking directly to AI agents.
- **High-Throughput SQLite FTS5 Index**: Ephemeral on-demand full-text search index for sub-millisecond symbol lookups without memory-heavy JSON loading.
- **Format-Agnostic Exports**: Convert snapshots into OpenAPI specifications, JSON Schema, Pydantic V2 models, Protobuf (`.proto`) messages/services, C++ headers, TypeScript interfaces, and scoped LLM prompt context templates with built-in hallucination guards.
- **Structural Diffing & Semantic Changelogs**: Compare snapshots to generate Markdown changelogs, classifying changes into breaking vs. non-breaking updates across signatures, modifiers, and microarchitecture capabilities.
- **Python Type Stub Generation**: Reconstruct `.pyi` type stubs so that IDEs and language servers provide accurate autocompletion without needing frameworks installed.
- **Static Compliance Verification**: Benchmark candidate framework shims or transpiled modules against canonical reference snapshots, scoring API parity and reporting mismatches.

---

## 📦 Supported Frameworks & Hardware ISAs

| Framework / Target | Link / Origin | Description |
|:---|:---|:---|
| **AMD RDNA** | *Built-in* | AMD RDNA1-4 / CDNA GFX assembly instruction set and VOPD dual-issue profiles |
| **Array API** | [data-apis.org](https://data-apis.org/array-api/latest/) | Python Array API Standard (v2025.12) functions, creation, and linear algebra ops |
| **ATen** | [pytorch.org/cppdocs](https://pytorch.org/cppdocs/) | PyTorch ATen C++ core operator schemas and dispatch signatures |
| **Awkward Array** | [awkward-array.org](https://awkward-array.org/) | Nested, variable-sized data manipulation and ragged array operations |
| **Bohrium** | [bh107.org](https://bh107.org/) | Automatic parallelization array runtime for Python/NumPy |
| **C++ Runtime** | *Built-in* | Standard C++23 / PyBind11 math, memory, and native tensor runtime intrinsics |
| **Chex** | [chex.readthedocs.io](https://chex.readthedocs.io/) | JAX testing, assertion, dataclass, and PyTree validation utilities |
| **CuPy** | [cupy.dev](https://cupy.dev/) | NumPy/SciPy-compatible array library for GPU-accelerated computing |
| **Dask** | [dask.org](https://dask.org/) | Library for parallel and distributed array computing in Python |
| **DeepSpeed** | [deepspeed.ai](https://www.deepspeed.ai/) | Extreme-scale deep learning optimization library |
| **DPNP** | [intelpython.github.io/dpnp](https://intelpython.github.io/dpnp/) | Data Parallel Extension for NumPy on SYCL/oneAPI devices |
| **FlashAttention** | [github.com/Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | Fast and memory-efficient exact attention kernels (`flash_attn`) |
| **Flax (NNX)** | [flax.readthedocs.io](https://flax.readthedocs.io/) | Neural network library and ecosystem for JAX |
| **Grain** | [google-grain.readthedocs.io](https://google-grain.readthedocs.io/) | Deterministic, multiprocess data loading and transformation pipeline for JAX |
| **HTML DSL** | *Built-in* | Declarative HTML tags and attribute snapshot schema |
| **HuggingFace** | [huggingface.co](https://huggingface.co/) | Transformers, Diffusers, and Tokenizers API signatures |
| **JAX** | [jax.readthedocs.io](https://jax.readthedocs.io/) | Composable transformations of Python+NumPy programs |
| **Keras** | [keras.io](https://keras.io/) | Multi-backend deep learning API |
| **LaTeX DSL** | *Built-in* | Standard LaTeX mathematical environments and formatting macros |
| **MaxText** | [github.com/AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) | Performant and highly scalable JAX LLM implementation |
| **Metal (MSL)** | *Built-in* | Apple Metal Shading Language (MSL 4.1) math, atomic, SIMD-group, and matrix intrinsics |
| **ML-Switcheroo IR** | *Built-in* | Universal `LogicalGraph`/`IRGraph`, `LogicalNode`/`IRNode`, `FrozenLogicalGraph`, `TensorSpec`, `CanonicalOpFamily`, `DTYPE_TRANSFER_REGISTRY`, `@runtime_checkable` protocols, algebraic `typeclasses` (`Result`, `Validation`, `NonEmpty`, `Monoid`, `Codec`, `Pretty`, `Endo`), `IrDomainError`, `ProvenGraph` cumulative phantom proofs, and compiler IR APIs (v0.0.11, 229 symbols) |
| **MLIR** | [mlir.llvm.org](https://mlir.llvm.org/) | Core MLIR dialects (`arith`, `math`, `tensor`, `linalg`, `scf`, `gpu`, etc.) via TableGen |
| **MLX** | [ml-explore.github.io/mlx](https://ml-explore.github.io/mlx/) | Array framework optimized for Apple Silicon |
| **NCCL** | [developer.nvidia.com/nccl](https://developer.nvidia.com/nccl) | NVIDIA Collective Communications Library primitives (`all_reduce`, `all_gather`, etc.) |
| **Numba** | [numba.pydata.org](https://numba.pydata.org/) | LLVM JIT compiler decorators, vectorize, guvectorize, and CUDA kernel APIs |
| **NumPy** | [numpy.org](https://numpy.org/) | The fundamental package for scientific computing with Python |
| **NVIDIA PTX** | *Built-in* | NVIDIA Parallel Thread Execution (PTX) ISA, state spaces, and type qualifiers |
| **NVIDIA SASS** | *Built-in* | NVIDIA SASS GPU assembly instruction set and cycle-accurate control codes |
| **ONNX Spec** | [onnx.ai](https://onnx.ai/) | Open Neural Network Exchange operator schemas, attributes, and type constraints |
| **ONNXRuntime** | [onnxruntime.ai](https://onnxruntime.ai/) | Cross-platform, high-performance ML inferencing accelerator |
| **Optax** | [optax.readthedocs.io](https://optax.readthedocs.io/) | Gradient processing and optimization library for JAX |
| **Orbax** | [orbax.readthedocs.io](https://orbax.readthedocs.io/) | Checkpointing and persistence library for JAX |
| **Pax** | [github.com/google/paxml](https://github.com/google/paxml) | JAX-based high-performance machine learning framework |
| **PyArrow Compute** | [arrow.apache.org](https://arrow.apache.org/docs/python/compute.html) | Apache Arrow vectorized columnar compute kernels (`pyarrow.compute`) |
| **PyTorch** | [pytorch.org](https://pytorch.org/) | Dynamic neural networks, ATen operators, and native C-extensions |
| **Safetensors** | [huggingface.co/docs/safetensors](https://huggingface.co/docs/safetensors/) | Safe, zero-copy tensor serialization across PyTorch, NumPy, JAX, and TensorFlow |
| **SciPy** | [scipy.org](https://scipy.org/) | Fundamental scientific computing algorithms (`scipy.special`, `scipy.linalg`, `scipy.signal`, `scipy.fft`) |
| **Scikit-Learn** | [scikit-learn.org](https://scikit-learn.org/) | Classical machine learning algorithms in Python |
| **Sparse** | [sparse.pydata.org](https://sparse.pydata.org/) | Multidimensional sparse arrays (`COO`, `GCXS`, `DOK`) adhering to the Array API |
| **StableHLO** | [github.com/openxla/stablehlo](https://github.com/openxla/stablehlo) | Backward-compatible ML compiler operations, attributes, and regions |
| **TensorFlow** | [tensorflow.org](https://www.tensorflow.org/) | End-to-end open source platform for machine learning |
| **TikZ DSL** | *Built-in* | Declarative diagramming and vector geometry DSL schema |
| **TorchAudio** | [pytorch.org/audio](https://pytorch.org/audio/) | Audio and signal processing transforms and functionals for PyTorch |
| **TorchVision** | [pytorch.org/vision](https://pytorch.org/vision/) | Computer vision operators, bounding box utilities, and image transforms for PyTorch |
| **Triton** | [triton-lang.org](https://triton-lang.org/) | Python-like programming language for high-throughput GPU kernels |
| **WASM SIMD** | *Built-in* | WebAssembly 3.0 / 128-bit SIMD (`v128`) and relaxed SIMD instruction intrinsics |
| **WebGL2 / GLSL** | *Built-in* | WebGL2 context APIs and GLSL ES 3.00 shader built-in functions |
| **WGSL (WebGPU)** | *Built-in* | WebGPU Shading Language built-in functions, subgroup ops, and atomic primitives |

---

## 🚀 Installation

Requires **Python >= 3.10**.

```bash
pip install ml-ecosystem-snapshots
```

### Installation Extras

```bash
# Install with heavy framework dependencies for live extraction
pip install "ml-ecosystem-snapshots[frameworks]"

# Install host-compatible or Linux x86_64 GPU/runtime framework bundles
pip install "ml-ecosystem-snapshots[host]"
pip install "ml-ecosystem-snapshots[linux_x64]"

# Install with development and code generation tools
pip install "ml-ecosystem-snapshots[generate]"

# Install with full test dependencies
pip install "ml-ecosystem-snapshots[test]"
```

*(Note: Running the CLI to diff, export, ground, or check existing pre-bundled JSON snapshots requires **zero** heavy ML dependencies.)*

---

## 💻 CLI Usage

The tool provides an extensive command line interface via `ml_ecosystem_snapshots`:

### 1. Capture Snapshots

Extract API structures from your local environment and save them as JSON:

```bash
ml_ecosystem_snapshots capture torch jax keras --out-dir ./snapshots
```
*Flags:*
- `--out-dir`: Output directory for generated JSON snapshots (default: `snapshots`).
- `--include-nonpublic`: Captures internal and private APIs (`_` prefix).

### 2. Check Implementation Compliance

Test a local module's API compliance against a canonical reference snapshot:

```bash
ml_ecosystem_snapshots check ./snapshots/torch_v2.16.0.json ./my_project/src/my_torch_shim \
    --reference-prefix torch --target-prefix my_project.my_torch_shim
```

### 3. Diff & Semantic Changelogs

Compare two snapshots to detect additions, deletions, and breaking/non-breaking signature shifts:

```bash
ml_ecosystem_snapshots diff ./snapshots/jax_v0.12.0.json ./snapshots/jax_v0.12.1.json --changelog
```

### 4. Generate Python Type Stubs (`.pyi`)

Export snapshots back into PEP-484 `.pyi` type stubs with sanitized signatures and overload definitions:

```bash
ml_ecosystem_snapshots generate-stubs --input ./snapshots/torch_v2.16.0.json --out-dir ./stubs/
```

### 5. Multi-Target Schema & Prompt Export

Export framework definitions to standard schemas, C++/TypeScript bindings, or compact LLM prompt context:

```bash
# Export to Pydantic V2 models
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format pydantic --out-dir ./models/

# Export to OpenAPI 3.0 or JSON Schema specifications
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format openapi --out-dir ./openapi/
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format json_schema --out-dir ./schemas/

# Export to Protobuf v3, C++ headers, or TypeScript interfaces
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format protobuf --out-dir ./proto/
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format cpp_header --out-dir ./include/
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format typescript --out-dir ./ts/

# Export compact, typed LLM or hardware/compiler prompt contexts with hallucination guards
# (llm_prompt, scoped_prompt, sass_prompt, ptx_prompt, rdna_prompt, mlir_prompt, stablehlo_prompt)
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format llm_prompt --out-dir ./prompts/
ml_ecosystem_snapshots export --input ./snapshots/torch_v2.16.0.json --format scoped_prompt --out-dir ./prompts/
```

### 6. Hardware ISA, Compiler Dialect & Domain Verification

Directly validate assembly snippets, compiler IR, shaders, and domain operations (`check-onnx`, `check-metal`, `check-wasm`, `check-webgl`, `check-cpp`, `check-array-api`, `check-scipy`, `check-torchvision`, `check-torchaudio`, `check-safetensors`, `check-aten`, `check-nccl`, `check-flash-attention`, `check-chex`, `check-grain`, `check-orbax`, `check-optax`) from the terminal:

```bash
# Validate NVIDIA SASS / PTX instructions against target SM architecture
ml_ecosystem_snapshots check-sass WGMMA --sm-arch sm_90 --modifiers .F16
ml_ecosystem_snapshots check-ptx ld --types .f32 --state-space .global --sm-arch sm_80

# Validate AMD RDNA instruction against RDNA3 architecture
ml_ecosystem_snapshots check-rdna v_dual_fmac_f32 --gfx-arch GFX11/RDNA3

# Validate Core MLIR, StableHLO, WebGPU WGSL, ONNX, Metal, and ecosystem ops
ml_ecosystem_snapshots check-mlir arith.addf --operands-count 2
ml_ecosystem_snapshots check-stablehlo stablehlo.dot_general --operands-count 2 --attributes dot_dimension_numbers
ml_ecosystem_snapshots check-wgsl storageStore --inputs-count 3
ml_ecosystem_snapshots check-onnx Conv --inputs-count 3 --attributes kernel_shape,strides
```

### 7. Snapshot Management & Local Cache

```bash
# List all pre-bundled and locally cached snapshots
ml_ecosystem_snapshots list-snapshots

# Download official pre-compiled snapshot releases into cache
ml_ecosystem_snapshots pull torch@2.16.0
ml_ecosystem_snapshots download-all

# Cryptographically verify the integrity of cached snapshot files
ml_ecosystem_snapshots verify-local-cache

# Rebuild or query the local SQLite FTS5 search index
ml_ecosystem_snapshots index --rebuild
```

---

## 🤖 Model Context Protocol (MCP) Server

`ml-ecosystem-snapshots` includes a built-in Model Context Protocol (MCP) server that connects LLM coding assistants and transpiler agents to ground-truth framework signatures in real time via JSON-RPC 2.0.

### Starting the Server

```bash
ml_ecosystem_snapshots mcp
```

### Available MCP Tools (29 Tools)

| Tool Name | Description |
|:---|:---|
| `get_api_signature` | Look up exact parameter types, kinds, defaults, and return specifications. |
| `search_apis` | Search available framework operations and mnemonics by keyword or prefix. |
| `check_hallucination` | Verify whether an API path or keyword arguments represent LLM hallucinations. |
| `explain_anti_pattern` | Provide canonical migration advice for common cross-framework anti-patterns. |
| `check_code_block` | Batch verify an entire code block for nonexistent APIs and invalid kwargs. |
| `translate_concept_arguments` | Translate arguments across frameworks (e.g. PyTorch `dim` to NumPy `axis`). |
| `check_sass_instruction` | Validate NVIDIA SASS assembly against target compute capabilities (`sm_70`–`sm_100`). |
| `check_rdna_instruction` | Validate AMD RDNA/CDNA assembly against GFX generations (`GFX9`–`GFX12`). |
| `check_ptx_instruction` | Validate NVIDIA PTX instructions, type qualifiers, state spaces, and scopes. |
| `check_mlir_op` | Verify MLIR dialect operations against TableGen ODS traits and type constraints. |
| `check_stablehlo_op` | Verify StableHLO operation attributes, dimensions, and region signatures. |
| `check_wgsl_op` | Verify WebGPU WGSL shader operations and storage/workgroup intrinsics. |
| `check_onnx_op` | Verify ONNX operator inputs, domains, and attributes against specification. |
| `check_metal_op` | Verify Apple Metal Shading Language (MSL) compute operations and address spaces. |
| `check_wasm_instruction` | Verify WebAssembly 3.0 / 128-bit SIMD instructions and operand counts. |
| `check_webgl_op` | Verify WebGL 2.0 / GLSL ES 3.00 context and shader built-in operations. |
| `check_cpp_op` | Verify C++23 / PyBind11 runtime math, memory, and tensor buffer intrinsics. |
| `check_array_api_op` | Verify Python Array API Standard operations, inputs, and keyword arguments. |
| `check_scipy_op` | Verify SciPy scientific computing operations (`special`, `linalg`, `signal`, `fft`). |
| `check_torchvision_op` | Verify TorchVision computer vision operators and transforms. |
| `check_torchaudio_op` | Verify TorchAudio signal and audio processing operations. |
| `check_safetensors_op` | Verify SafeTensors serialization and zero-copy loading operations. |
| `check_aten_op` | Verify PyTorch ATen C++ core operator schemas and dispatch arguments. |
| `check_nccl_op` | Verify NCCL/RCCL collective communication primitives. |
| `check_flash_attention_op` | Verify FlashAttention / PagedAttention kernel signatures and arguments. |
| `check_chex_op` | Verify Chex assertions, dataclasses, fake contexts, and test variants. |
| `check_grain_op` | Verify Grain (`grain` / `grain.python`) datasets, samplers, and loaders. |
| `check_orbax_op` | Verify Orbax Checkpoint and Export managers, handlers, and arguments. |
| `check_optax_op` | Verify Optax optimizers, gradient transformations, losses, and schedules. |

### Client Configuration Examples

#### Cursor (`.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "ml-ecosystem-snapshots": {
      "command": "python",
      "args": ["-m", "ml_ecosystem_snapshots.mcp_server"]
    }
  }
}
```

#### Claude Desktop (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "ml-ecosystem-snapshots": {
      "command": "python",
      "args": ["-m", "ml_ecosystem_snapshots.mcp_server"]
    }
  }
}
```

#### Gemini CLI
```json
{
  "mcpServers": {
    "ml-ecosystem-snapshots": {
      "command": "python",
      "args": ["-m", "ml_ecosystem_snapshots.mcp_server"]
    }
  }
}
```

---

## 🛠️ Python SDK Usage

### 1. Snapshot Extraction & Diffing

```python
from ml_ecosystem_snapshots import (
    DIFF_RESULT_MONOID,
    Ok,
    Valid,
    extract_snapshot,
    upgrade_to_deterministic,
    upgrade_to_hydrated,
    write_snapshot,
)
from ml_ecosystem_snapshots.diff import diff_snapshots, generate_changelog

# Total extraction returning Result[SnapshotDomainError, ProvenSnapshot[EnvelopeValidPhase]]
snap_res = extract_snapshot("ir")

if isinstance(snap_res, Ok):
    proven_env = snap_res.value
    print(f"Captured {proven_env.target} v{proven_env.version}")
    write_snapshot("ir", proven_env, output_dir="./snapshots")

    # Promote through cumulative covariant Validation proof phases
    hydrated_val = upgrade_to_hydrated(proven_env)
    if isinstance(hydrated_val, Valid):
        det_val = upgrade_to_deterministic(hydrated_val.value)
        print("Determinism verified:", isinstance(det_val, Valid))

# Compose sequential snapshot diffs via DIFF_RESULT_MONOID
# net_diff = DIFF_RESULT_MONOID.combine(diff_snapshots(v1, v2), diff_snapshots(v2, v3))
# print(generate_changelog(net_diff))
```

### 2. Anti-Hallucination Grounding SDK

```python
from ml_ecosystem_snapshots.grounding import (
    GroundingEngine,
    validate_python_call,
    validate_sass_instruction,
    validate_stablehlo_op,
)

engine = GroundingEngine()

# 1. Verify a Python API call and catch hallucinated kwargs
report = validate_python_call(
    framework="torch",
    api_path="torch.sum",
    args=[],
    kwargs={"input": None, "axis": 0},  # Hallucination: 'axis' instead of 'dim'
    engine=engine,
)

if not report.is_grounded:
    for diag in report.diagnostics:
        print(f"[{diag.severity}] {diag.message} -> Suggested: {diag.suggested_fix}")

# 2. Verify GPU assembly against target architecture
sass_report = validate_sass_instruction(
    mnemonic="WGMMA",
    architecture="sm_80",  # WGMMA is sm_90+ only
    operands=["R0", "R1"],
    engine=engine,
)
print("SASS Grounded:", sass_report.is_grounded)

# 3. Verify StableHLO compiler operations
hlo_report = validate_stablehlo_op(
    op_name="stablehlo.dot_general",
    operand_types=["tensor<128x64xf32>", "tensor<64x256xf32>"],
    attributes={},  # Missing required dot_dimension_numbers
    engine=engine,
)
print("StableHLO Grounded:", hlo_report.is_grounded)
```

---

## 🛡️ The Ecosystem & Preventing LLM Hallucinations

`ml-ecosystem-snapshots` serves as the ground-truth contract for a broader suite of cross-framework translation and compilation tools:

- **[ml-switcheroo](https://github.com/SamuelMarks/ml-switcheroo)**: Universal compiler and transpiler solving the $O(N^2)$ ML interoperability problem by translating dialects (PyTorch, JAX, TensorFlow) through a canonical intermediate representation.
- **[ml-switcheroo-compiler](https://github.com/SamuelMarks/ml-switcheroo-compiler)**: Core execution backend lowering Unified IR into WebGPU and WASM SIMD binaries for zero-dependency execution.
- **[zero-zoo](https://github.com/SamuelMarks/zero-zoo)**: Verification matrix ensuring that lightweight API shells (like `zero-pytorch` and `zero-jax`) produce float-for-float identical results compared to native frameworks.

---

## 🤝 Contribution & Development

We welcome contributions.

```bash
# Setup environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r test-requirements.txt
pip install -e .

# Run test suite and verification gates (100% line, branch, function, typing & docstring coverage)
ruff check .
python3 -m mypy --config-file pyproject.toml
python3 scripts/lint_typing.py
python3 scripts/lint_docstrings.py
interrogate -vv -f 100 -M -i -c pyproject.toml src scripts tests
pytest --cov=src/ml_ecosystem_snapshots --cov=scripts --cov-branch --cov-fail-under=100
python3 scripts/check_function_coverage.py
```

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
