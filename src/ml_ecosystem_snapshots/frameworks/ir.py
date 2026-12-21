"""ML-Switcheroo IR API Snapshot Extractor.

Dynamically introspects live `ml_switcheroo_ir` (when installed) or Tier-0
`ml_switcheroo_types` paired with canonical Tier-2 IR symbol specifications
so the IR snapshot stays in strict 1-to-1 parity without requiring an upward
runtime dependency from `ml-ecosystem-snapshots` to `ml-switcheroo-ir`.
"""

from __future__ import annotations

import enum
import importlib
import inspect
import types
import typing

import ml_switcheroo_types as sw_types
import typing_extensions
from ml_switcheroo_types.ghost import (
    GhostParam,
    GhostRef,
    ParameterKind,
    SemanticTier,
)

from ml_ecosystem_snapshots.introspection.runtime_boundary import (
    LivePythonTarget,
    get_member_dict,
    get_runtime_signature,
)
from ml_ecosystem_snapshots.introspection.sanitize import (
    default_value_or_none,
    sanitize_param_default,
    sanitize_type_str,
)

IR_EXPORTED_SYMBOLS: tuple[str, ...] = (
    "ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE",
    "ACYCLIC_CSE_PASS",
    "ACYCLIC_DCE_PASS",
    "ACYCLIC_SHAPE_CONSTANT_PROP_PASS",
    "ALLOWED_STRUCTURAL_BOUNDARY_ATTRS",
    "ALL_DIALECT_CATALOG_WITNESSES",
    "ARRAY_API_REGISTRY",
    "ATEN_REGISTRY",
    "AcyclicAndSchemaPhase",
    "AcyclicGraphPass",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "ArrayBufferProtocol",
    "AttrTerm",
    "AttributeValue",
    "AutodiffSentinelProtocol",
    "BaseFrontend",
    "BoundedLattice",
    "CANONICAL_OPTIMIZE_PIPELINE",
    "CHEX_REGISTRY",
    "COMMON_FRONTEND_TO_ONNX_OP_ALIASES",
    "CSE_PASS",
    "CanonicalOpFamily",
    "Codec",
    "CodecError",
    "CompilerBackend",
    "CustomRuleHandleProtocol",
    "CyclicGraphError",
    "DCE_PASS",
    "DEFAULT_SHAPE_RULE_REGISTRY",
    "DTYPE_TRANSFER_REGISTRY",
    "DType",
    "DTypeLikeProtocol",
    "DTypeTransferContext",
    "DTypeTransferFn",
    "DependencyConfig",
    "DeviceLikeProtocol",
    "DiagnosticSeverity",
    "DialectCatalogWitness",
    "DialectDomain",
    "DimensionType",
    "DimensionValue",
    "EdgeList",
    "Endo",
    "EndoRewrite",
    "Eq",
    "Err",
    "ExtendedGhostRef",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FrozenLogicalEdge",
    "FrozenLogicalGraph",
    "FrozenLogicalNode",
    "FullyVerifiedPhase",
    "GRAIN_REGISTRY",
    "GhostOverload",
    "GhostParam",
    "GraphCycleDiagnosticError",
    "GraphFrontend",
    "GraphTransformPass",
    "GroundedPhase",
    "GroundingAuditBatchError",
    "GroundingDiagnostic",
    "GroundingReport",
    "HashableWitness",
    "IRGraph",
    "IRNode",
    "IR_DOMAIN_ERROR_EQ",
    "IR_DOMAIN_ERROR_PRETTY",
    "IdentifierKind",
    "IdentifierParseError",
    "InitializerValue",
    "Invalid",
    "IrBoundaryException",
    "IrCodecDecodeError",
    "IrDomainError",
    "JsonCodec",
    "LOGICAL_GRAPH_EQ",
    "LOGICAL_GRAPH_PRETTY",
    "LOGICAL_NODE_EQ",
    "LOGICAL_NODE_REWRITE",
    "LogicalAxis",
    "LogicalEdge",
    "LogicalGraph",
    "LogicalMesh",
    "LogicalNode",
    "LoopOptionsProtocol",
    "MLIR_REGISTRY",
    "MeshAxisName",
    "MeshLikeProtocol",
    "MeshMappingConfig",
    "MicrobatchSplittingConfig",
    "Monoid",
    "NoTangent",
    "NodeDict",
    "NodeId",
    "NonBoolInt",
    "NonEmpty",
    "NonNegativeInt",
    "ODL_CATALOG",
    "OPTAX_REGISTRY",
    "ORBAX_REGISTRY",
    "Ok",
    "OpName",
    "OpSchemaConfig",
    "Ord",
    "Ordering",
    "ParameterTranslationEngine",
    "PartialIso",
    "PartitionSpec",
    "PipelineScheduleConfig",
    "PipelineTopologyConfig",
    "Polynomial",
    "PortRef",
    "PositiveInt",
    "Pretty",
    "ProvenGraph",
    "PythonExprEmit",
    "QualifiedOpKey",
    "RecursiveFold",
    "Result",
    "Ring",
    "SHAPE_CONSTANT_PROP_PASS",
    "SHAPE_RULE_REGISTRY_MONOID",
    "STRUCTURAL_BOUNDARY_DOMAINS",
    "SchedulePhaseConfig",
    "SchemaValidPhase",
    "SchemaValidationBatchError",
    "Semigroup",
    "Semiring",
    "ShapeInferenceRuleRegistry",
    "ShapeMetadataType",
    "ShapeMismatchError",
    "ShapeTracker",
    "ShapeTransferWitness",
    "ShapeUnificationError",
    "ShardingValidPhase",
    "ShardingValidationBatchError",
    "SsaValueName",
    "StageCommunicationConfig",
    "SubgraphLikeProtocol",
    "SymBinaryOp",
    "SymCondition",
    "SymConst",
    "SymExpr",
    "SymInt",
    "SymNode",
    "SymPiecewise",
    "SymUnaryOp",
    "SymVar",
    "SymbolicConstraintTracker",
    "SymbolicDimProtocol",
    "SymbolicIntWrapperProtocol",
    "SymbolicNodeProtocol",
    "SymbolicSolver",
    "TensorShape",
    "TensorSpec",
    "TranslationIsoError",
    "Valid",
    "Validation",
    "ValidatorConfig",
    "VersionedOutputList",
    "WebRTCPeerConfig",
    "WebRTCSignalingTopology",
    "ZeroTangent",
    "broadcast_dimension",
    "broadcast_shapes",
    "canonical_family_domain",
    "canonicalize_common_op_alias",
    "collect_unit_validations_ne",
    "compose_acyclic_passes",
    "compose_passes",
    "eliminate_common_subexpressions",
    "eliminate_dead_nodes",
    "embed_attribute_value",
    "estimate_communication_volume",
    "estimate_graph_communication_volume",
    "export_schemas",
    "export_to_python",
    "fixpoint_acyclic_pass",
    "fixpoint_graph_pass",
    "fold_logical_graph",
    "format_ir_domain_error",
    "freeze_graph",
    "from_error_sequence",
    "generate_typescript_definitions",
    "get_abstract_op",
    "get_catalog_path",
    "get_json_schema",
    "graph_from_dict_result",
    "graph_from_json_result",
    "infer_op_output_dtype",
    "infer_op_output_dtype_result",
    "infer_op_output_shape",
    "infer_op_output_shape_result",
    "invalid_one",
    "is_dynamic_dimension",
    "is_non_bool_int",
    "is_structural_boundary_op",
    "is_symbolic_dimension",
    "lift_acyclic_pass",
    "matmul_shape",
    "nonempty_eq",
    "nonempty_hash",
    "nonempty_ord",
    "nonempty_pretty",
    "nonempty_semigroup",
    "normalize_axis",
    "normalize_dimension_tuple",
    "normalize_dtype",
    "normalize_optional_dtype",
    "project_attribute_value",
    "propagate_shapes_and_constants",
    "prove_acyclic_sorted",
    "prove_fully_verified",
    "prove_grounded",
    "prove_schema_valid",
    "prove_sharding_valid",
    "resolve_canonical_op_domain",
    "rewrite_logical_graph_bottom_up",
    "thaw_graph",
    "to_boundary_exception",
    "topological_sort",
    "traverse_validation_ne",
    "upgrade_to_fully_verified",
    "upgrade_to_schema_valid",
    "upgrade_to_sharding_valid",
    "validation_ne_to_tuple",
    "validation_tuple_to_ne",
)

_IrFallbackParamTuple: typing_extensions.TypeAlias = "tuple[str, str, str | None, str | None]"
_IrFallbackSymbolTuple: typing_extensions.TypeAlias = (
    "tuple[str, str, str, tuple[_IrFallbackParamTuple, ...], str | None]"
)

_CANONICAL_IR_ONLY_SPECS: tuple[_IrFallbackSymbolTuple, ...] = (
    (
        "ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE",
        "function",
        "Proof-preserving optimization pass witness over ``ProvenGraph[AcyclicSortedPhase]``.",
        (("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSortedPhase]"),),
        "ProvenGraph[AcyclicSortedPhase]",
    ),
    (
        "ACYCLIC_CSE_PASS",
        "function",
        "Proof-preserving optimization pass witness over ``ProvenGraph[AcyclicSortedPhase]``.",
        (("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSortedPhase]"),),
        "ProvenGraph[AcyclicSortedPhase]",
    ),
    (
        "ACYCLIC_DCE_PASS",
        "function",
        "Proof-preserving optimization pass witness over ``ProvenGraph[AcyclicSortedPhase]``.",
        (("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSortedPhase]"),),
        "ProvenGraph[AcyclicSortedPhase]",
    ),
    (
        "ACYCLIC_SHAPE_CONSTANT_PROP_PASS",
        "function",
        "Proof-preserving optimization pass witness over ``ProvenGraph[AcyclicSortedPhase]``.",
        (("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSortedPhase]"),),
        "ProvenGraph[AcyclicSortedPhase]",
    ),
    ("ALLOWED_STRUCTURAL_BOUNDARY_ATTRS", "class", "frozenset() -> empty frozenset object", (), None),
    ("ALL_DIALECT_CATALOG_WITNESSES", "class", "Built-in immutable sequence.", (), None),
    (
        "ARRAY_API_REGISTRY",
        "class",
        "Thread-safe lazy operator registry with secondary alias index resolution.",
        (),
        None,
    ),
    ("ATEN_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    (
        "AcyclicGraphPass",
        "class",
        "Proof-preserving optimization pass witness over ``ProvenGraph[AcyclicSortedPhase]``.",
        (
            ("name", "POSITIONAL_OR_KEYWORD", None, "str"),
            (
                "apply_acyclic",
                "POSITIONAL_OR_KEYWORD",
                None,
                "Callable[[ProvenGraph[AcyclicSortedPhase]], ProvenGraph[AcyclicSortedPhase]]",
            ),
        ),
        None,
    ),
    ("BaseFrontend", "class", "Base class for frontend registry typing.", (), None),
    (
        "CANONICAL_OPTIMIZE_PIPELINE",
        "function",
        "Composable endomorphism pass witness over ``LogicalGraph``.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    ("CHEX_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    ("COMMON_FRONTEND_TO_ONNX_OP_ALIASES", "class", "IR constant COMMON_FRONTEND_TO_ONNX_OP_ALIASES.", (), None),
    (
        "CSE_PASS",
        "function",
        "Composable endomorphism pass witness over ``LogicalGraph``.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "CanonicalOpFamily",
        "class",
        "Closed algebraic enumeration of canonical Tier-0 IR operator catalog families.",
        (),
        None,
    ),
    ("CompilerBackend", "class", "Abstract base class for compilation backends.", (), None),
    ("CyclicGraphError", "class", "Raised when a cycle is detected in a graph during topological sorting.", (), None),
    (
        "DCE_PASS",
        "function",
        "Composable endomorphism pass witness over ``LogicalGraph``.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "DependencyConfig",
        "class",
        "Configuration for synchronization dependencies between pipeline stages.",
        (
            ("source_stage", "KEYWORD_ONLY", None, "str"),
            ("target_stage", "KEYWORD_ONLY", None, "str"),
            ("offset_mb", "KEYWORD_ONLY", "0", "int"),
        ),
        None,
    ),
    (
        "EdgeList",
        "class",
        "Immutable tuple of ``LogicalEdge`` instances returned by ``LogicalGraph.edges``.",
        (("iterable", "POSITIONAL_ONLY", "()", None),),
        None,
    ),
    (
        "FROZEN_LOGICAL_GRAPH_EQ",
        "class",
        "Typeclass witness dictionary for equivalence relations over ``_T``.",
        (),
        None,
    ),
    (
        "FROZEN_LOGICAL_GRAPH_HASH",
        "class",
        "Typeclass witness dictionary pairing coherent equality and deterministic integer hashing.",
        (),
        None,
    ),
    (
        "FrozenLogicalEdge",
        "class",
        "Deeply immutable directed data-flow edge representation.",
        (
            ("source", "POSITIONAL_OR_KEYWORD", None, "NodeId"),
            ("target", "POSITIONAL_OR_KEYWORD", None, "NodeId"),
            ("source_idx", "POSITIONAL_OR_KEYWORD", "0", "int | None"),
            ("target_idx", "POSITIONAL_OR_KEYWORD", "0", "int"),
            ("value_name", "POSITIONAL_OR_KEYWORD", "None", "SsaValueName | None"),
        ),
        None,
    ),
    (
        "FrozenLogicalGraph",
        "class",
        "Deeply immutable computation graph snapshot for proof-carrying IR witnesses.",
        (
            ("name", "POSITIONAL_OR_KEYWORD", "'Model'", "str"),
            ("nodes", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[NodeId, FrozenLogicalNode], ...]"),
            ("inputs", "POSITIONAL_OR_KEYWORD", "()", "tuple[str, ...]"),
            ("input_specs", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, TensorSpec], ...]"),
            ("outputs", "POSITIONAL_OR_KEYWORD", "()", "tuple[str, ...]"),
            ("initializers", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, InitializerValue], ...]"),
            ("edges", "POSITIONAL_OR_KEYWORD", "()", "tuple[FrozenLogicalEdge, ...]"),
            ("edge_value_names", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[tuple[NodeId, int], SsaValueName], ...]"),
            ("mesh", "POSITIONAL_OR_KEYWORD", "<factory>", "LogicalMesh | MeshLikeProtocol | AttrTerm"),
            ("pipeline_topology", "POSITIONAL_OR_KEYWORD", "None", "PipelineTopologyConfig | None"),
            ("attributes", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, AttrTerm], ...]"),
            ("annotations", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, AttrTerm], ...]"),
            ("metadata", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, LoopOptionsProtocol | AttrTerm], ...]"),
            ("loop_options", "POSITIONAL_OR_KEYWORD", "None", "AttrTerm | LoopOptionsProtocol | None"),
            ("_node_index", "POSITIONAL_OR_KEYWORD", "<factory>", "Mapping[str, FrozenLogicalNode]"),
        ),
        None,
    ),
    (
        "FrozenLogicalNode",
        "class",
        "Deeply immutable computation node backed by tuples and closed ``AttrTerm`` values.",
        (
            ("id", "POSITIONAL_OR_KEYWORD", None, "NodeId"),
            ("op_type", "POSITIONAL_OR_KEYWORD", None, "OpName"),
            ("domain", "POSITIONAL_OR_KEYWORD", "'ai.onnx'", "DialectDomain"),
            ("version", "POSITIONAL_OR_KEYWORD", "1", "int"),
            ("attributes", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, AttrTerm], ...]"),
            ("inputs", "POSITIONAL_OR_KEYWORD", "()", "tuple[str, ...]"),
            ("outputs", "POSITIONAL_OR_KEYWORD", "()", "tuple[SsaValueName, ...]"),
            ("shape_metadata", "POSITIONAL_OR_KEYWORD", "None", "tuple[DimensionType, ...] | None"),
            ("source_ast_ref", "POSITIONAL_OR_KEYWORD", "None", "str | int | None"),
            ("sharding", "POSITIONAL_OR_KEYWORD", "None", "PartitionSpec | str | AttrTerm | None"),
            ("dtype", "POSITIONAL_OR_KEYWORD", "None", "DType | None"),
            ("output_specs", "POSITIONAL_OR_KEYWORD", "()", "tuple[TensorSpec, ...]"),
            ("subgraphs", "POSITIONAL_OR_KEYWORD", "()", "tuple[tuple[str, FrozenLogicalGraph | AttrTerm], ...]"),
            ("device", "POSITIONAL_OR_KEYWORD", "None", "str | DeviceLikeProtocol | None"),
            ("stream", "POSITIONAL_OR_KEYWORD", "None", "str | int | None"),
            ("strides", "POSITIONAL_OR_KEYWORD", "None", "tuple[int, ...] | None"),
        ),
        None,
    ),
    ("GRAIN_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    ("GraphFrontend", "class", "Produces LogicalGraph from code via parse/lift chain.", (), None),
    (
        "GraphTransformPass",
        "class",
        "Composable endomorphism pass witness over ``LogicalGraph``.",
        (
            ("name", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("apply", "POSITIONAL_OR_KEYWORD", None, "Callable[[LogicalGraph], LogicalGraph]"),
        ),
        None,
    ),
    (
        "IRGraph",
        "class",
        "Represents a computational model or function definition.",
        (
            ("name", "POSITIONAL_OR_KEYWORD", "'Model'", "str"),
            (
                "nodes",
                "POSITIONAL_OR_KEYWORD",
                "None",
                "Mapping[str, LogicalNode] | NodeDict | Sequence[LogicalNode] | None",
            ),
            ("outputs", "POSITIONAL_OR_KEYWORD", "None", "Sequence[str] | None"),
            ("mesh", "POSITIONAL_OR_KEYWORD", "None", "LogicalMesh | MeshLikeProtocol | AttributeValue"),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("input_specs", "KEYWORD_ONLY", "<factory>", "dict[str, ml_switcheroo_ir.types.TensorSpec]"),
            (
                "initializers",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[ForwardRef('InitializerValue')] | collections.abc.Mapping[str, ForwardRef('InitializerValue')], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[ForwardRef('InitializerValue')] | collections.abc.Mapping[str, ForwardRef('InitializerValue')], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]]",
            ),
            ("pipeline_topology", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.distributed.PipelineTopologyConfig | None"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "annotations",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation, ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "metadata",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation] | ml_switcheroo_ir.protocols.LoopOptionsProtocol | NoneType, ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("sorted_nodes", "KEYWORD_ONLY", "None", "list[ml_switcheroo_ir.graph.LogicalNode] | None"),
            (
                "loop_options",
                "KEYWORD_ONLY",
                "None",
                "Annotated[dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | ml_switcheroo_ir.protocols.LoopOptionsProtocol | None, ml_switcheroo_ir.graph._LoopOptionsFieldPydanticAnnotation]",
            ),
        ),
        None,
    ),
    (
        "IRNode",
        "class",
        "Represents a computation unit (Layer) in the graph.",
        (
            ("id", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("op_type", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("domain", "POSITIONAL_OR_KEYWORD", "'ai.onnx'", "str"),
            ("version", "POSITIONAL_OR_KEYWORD", "1", "int"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("outputs", "KEYWORD_ONLY", "<factory>", "ml_switcheroo_ir.graph.VersionedOutputList"),
            (
                "shape_metadata",
                "KEYWORD_ONLY",
                "None",
                "tuple[Annotated[int | str | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol, ml_switcheroo_ir.shapes.ast._DimensionTypePydanticAnnotation], ...] | None",
            ),
            (
                "source_ast_ref",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
            (
                "sharding",
                "KEYWORD_ONLY",
                "None",
                "Annotated[ml_switcheroo_ir.distributed.PartitionSpec | str | dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | None, ml_switcheroo_ir.graph._ShardingFieldPydanticAnnotation]",
            ),
            ("dtype", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.types.DType | None"),
            ("output_specs", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.types.TensorSpec]"),
            (
                "subgraphs",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[ml_switcheroo_ir.graph.LogicalGraph | Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "device",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | ml_switcheroo_ir.protocols.DeviceLikeProtocol | None, ml_switcheroo_ir.graph._DeviceFieldPydanticAnnotation]",
            ),
            (
                "stream",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
        ),
        None,
    ),
    ("LOGICAL_GRAPH_EQ", "class", "Typeclass witness dictionary for equivalence relations over ``_T``.", (), None),
    (
        "LOGICAL_GRAPH_PRETTY",
        "class",
        "Typeclass witness dictionary for deterministic human-readable text rendering (Haskell ``Pretty``).",
        (),
        None,
    ),
    ("LOGICAL_NODE_EQ", "class", "Typeclass witness dictionary for equivalence relations over ``_T``.", (), None),
    (
        "LOGICAL_NODE_REWRITE",
        "class",
        "First-order structural tree/DAG rewrite witness (Haskell ``Uniplate`` / ``Plated``).",
        (),
        None,
    ),
    (
        "LogicalAxis",
        "class",
        "Represents a named dimension for tensor sizes and sharding (e.g., 'batch', 'embed', 'heads').",
        (("name", "POSITIONAL_OR_KEYWORD", None, "str"), ("size", "POSITIONAL_OR_KEYWORD", "None", "int | None")),
        None,
    ),
    (
        "LogicalEdge",
        "class",
        "Represents a directed data-flow edge between two nodes in the graph.",
        (
            ("source", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("target", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("source_idx", "POSITIONAL_OR_KEYWORD", "0", "int | None"),
            ("target_idx", "POSITIONAL_OR_KEYWORD", "0", "int"),
            ("value_name", "POSITIONAL_OR_KEYWORD", "None", "str | None"),
        ),
        None,
    ),
    (
        "LogicalGraph",
        "class",
        "Represents a computational model or function definition.",
        (
            ("name", "POSITIONAL_OR_KEYWORD", "'Model'", "str"),
            (
                "nodes",
                "POSITIONAL_OR_KEYWORD",
                "None",
                "Mapping[str, LogicalNode] | NodeDict | Sequence[LogicalNode] | None",
            ),
            ("outputs", "POSITIONAL_OR_KEYWORD", "None", "Sequence[str] | None"),
            ("mesh", "POSITIONAL_OR_KEYWORD", "None", "LogicalMesh | MeshLikeProtocol | AttributeValue"),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("input_specs", "KEYWORD_ONLY", "<factory>", "dict[str, ml_switcheroo_ir.types.TensorSpec]"),
            (
                "initializers",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[ForwardRef('InitializerValue')] | collections.abc.Mapping[str, ForwardRef('InitializerValue')], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | bool | str | bytes | ml_switcheroo_ir.protocols.ArrayBufferProtocol | collections.abc.Sequence[ForwardRef('InitializerValue')] | collections.abc.Mapping[str, ForwardRef('InitializerValue')], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]], ml_switcheroo_ir.types._InitializerValuePydanticAnnotation]]",
            ),
            ("pipeline_topology", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.distributed.PipelineTopologyConfig | None"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "annotations",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation, ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "metadata",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation] | ml_switcheroo_ir.protocols.LoopOptionsProtocol | NoneType, ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("sorted_nodes", "KEYWORD_ONLY", "None", "list[ml_switcheroo_ir.graph.LogicalNode] | None"),
            (
                "loop_options",
                "KEYWORD_ONLY",
                "None",
                "Annotated[dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | ml_switcheroo_ir.protocols.LoopOptionsProtocol | None, ml_switcheroo_ir.graph._LoopOptionsFieldPydanticAnnotation]",
            ),
        ),
        None,
    ),
    (
        "LogicalMesh",
        "class",
        "Represents a multi-dimensional grid of devices for distributed execution.",
        (
            ("shape", "POSITIONAL_OR_KEYWORD", None, "Mapping[str, int]"),
            ("webrtc_topology", "POSITIONAL_OR_KEYWORD", "None", "WebRTCSignalingTopology | None"),
        ),
        None,
    ),
    (
        "LogicalNode",
        "class",
        "Represents a computation unit (Layer) in the graph.",
        (
            ("id", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("op_type", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("domain", "POSITIONAL_OR_KEYWORD", "'ai.onnx'", "str"),
            ("version", "POSITIONAL_OR_KEYWORD", "1", "int"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("outputs", "KEYWORD_ONLY", "<factory>", "ml_switcheroo_ir.graph.VersionedOutputList"),
            (
                "shape_metadata",
                "KEYWORD_ONLY",
                "None",
                "tuple[Annotated[int | str | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol, ml_switcheroo_ir.shapes.ast._DimensionTypePydanticAnnotation], ...] | None",
            ),
            (
                "source_ast_ref",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
            (
                "sharding",
                "KEYWORD_ONLY",
                "None",
                "Annotated[ml_switcheroo_ir.distributed.PartitionSpec | str | dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | None, ml_switcheroo_ir.graph._ShardingFieldPydanticAnnotation]",
            ),
            ("dtype", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.types.DType | None"),
            ("output_specs", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.types.TensorSpec]"),
            (
                "subgraphs",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[ml_switcheroo_ir.graph.LogicalGraph | Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "device",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | ml_switcheroo_ir.protocols.DeviceLikeProtocol | None, ml_switcheroo_ir.graph._DeviceFieldPydanticAnnotation]",
            ),
            (
                "stream",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
        ),
        None,
    ),
    ("MLIR_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    (
        "MeshMappingConfig",
        "class",
        "Configuration for mapping pipeline stages to accelerator devices.",
        (("devices_per_stage", "KEYWORD_ONLY", "1", "int"),),
        None,
    ),
    (
        "MicrobatchSplittingConfig",
        "class",
        "Configuration for microbatch splitting strategy and count.",
        (("strategy", "KEYWORD_ONLY", "'uniform'", "str"), ("num_microbatches", "KEYWORD_ONLY", "1", "int")),
        None,
    ),
    (
        "NoTangent",
        "class",
        "Represents a non-differentiable or structurally missing cotangent path.",
        (
            ("id", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("op_type", "KEYWORD_ONLY", "''", "str"),
            ("domain", "KEYWORD_ONLY", "'ai.onnx'", "str"),
            ("version", "KEYWORD_ONLY", "1", "int"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("outputs", "KEYWORD_ONLY", "<factory>", "ml_switcheroo_ir.graph.VersionedOutputList"),
            (
                "shape_metadata",
                "KEYWORD_ONLY",
                "None",
                "tuple[Annotated[int | str | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol, ml_switcheroo_ir.shapes.ast._DimensionTypePydanticAnnotation], ...] | None",
            ),
            (
                "source_ast_ref",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
            (
                "sharding",
                "KEYWORD_ONLY",
                "None",
                "Annotated[ml_switcheroo_ir.distributed.PartitionSpec | str | dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | None, ml_switcheroo_ir.graph._ShardingFieldPydanticAnnotation]",
            ),
            ("dtype", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.types.DType | None"),
            ("output_specs", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.types.TensorSpec]"),
            (
                "subgraphs",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[ml_switcheroo_ir.graph.LogicalGraph | Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "device",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | ml_switcheroo_ir.protocols.DeviceLikeProtocol | None, ml_switcheroo_ir.graph._DeviceFieldPydanticAnnotation]",
            ),
            (
                "stream",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
        ),
        None,
    ),
    (
        "NodeDict",
        "class",
        "Strictly typed mutable mapping from node IDs to ``LogicalNode`` instances with version tracking.",
        (
            (
                "mapping_or_iterable",
                "POSITIONAL_OR_KEYWORD",
                "None",
                "Mapping[str, LogicalNode] | Iterable[tuple[str, LogicalNode]] | None",
            ),
            ("kwargs", "VAR_KEYWORD", None, "LogicalNode"),
        ),
        None,
    ),
    ("ODL_CATALOG", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    ("OPTAX_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    ("ORBAX_REGISTRY", "class", "Thread-safe lazy operator registry with secondary alias index resolution.", (), None),
    (
        "ParameterTranslationEngine",
        "class",
        "Translates parameter and attribute names across frameworks based on concept maps.",
        (
            (
                "translations",
                "POSITIONAL_OR_KEYWORD",
                "None",
                "TranslationMap | Mapping[str, OperationTranslationSpec | Mapping[str, dict[str, RoleFrameworkMap]]] | None",
            ),
            ("concept_map_path", "POSITIONAL_OR_KEYWORD", "None", "str | None"),
        ),
        None,
    ),
    (
        "PartitionSpec",
        "class",
        "Describes how a tensor's dimensions are mapped to a logical mesh.",
        (("axes", "POSITIONAL_OR_KEYWORD", "()", "Sequence[PartitionAxisElement]"),),
        None,
    ),
    (
        "PipelineScheduleConfig",
        "class",
        "Configuration for ordered phases in a pipeline execution schedule.",
        (("phases", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.distributed.SchedulePhaseConfig]"),),
        None,
    ),
    (
        "PipelineTopologyConfig",
        "class",
        "Comprehensive specification for a distributed pipeline topology.",
        (
            ("microbatch_splitting", "KEYWORD_ONLY", None, "ml_switcheroo_ir.distributed.MicrobatchSplittingConfig"),
            ("mesh_mapping", "KEYWORD_ONLY", None, "ml_switcheroo_ir.distributed.MeshMappingConfig"),
            ("stage_communication", "KEYWORD_ONLY", None, "ml_switcheroo_ir.distributed.StageCommunicationConfig"),
            ("dependencies", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.distributed.DependencyConfig]"),
            ("schedule", "KEYWORD_ONLY", "None", "ml_switcheroo_ir.distributed.PipelineScheduleConfig | None"),
        ),
        None,
    ),
    (
        "ProvenGraph",
        "class",
        "Deeply immutable, covariant proof-carrying graph witness ``ProvenGraph[_ProofPhaseT_co]``.",
        (
            ("frozen_graph", "POSITIONAL_OR_KEYWORD", None, "FrozenLogicalGraph"),
            ("ordered_node_ids", "POSITIONAL_OR_KEYWORD", "()", "tuple[NodeId, ...]"),
        ),
        None,
    ),
    (
        "SHAPE_CONSTANT_PROP_PASS",
        "function",
        "Composable endomorphism pass witness over ``LogicalGraph``.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    ("STRUCTURAL_BOUNDARY_DOMAINS", "class", "frozenset() -> empty frozenset object", (), None),
    (
        "SchedulePhaseConfig",
        "class",
        "Configuration for an execution phase in a pipeline schedule.",
        (
            ("type", "KEYWORD_ONLY", "'1F1B'", "str"),
            ("operations", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("count_expression", "KEYWORD_ONLY", "'1'", "str"),
        ),
        None,
    ),
    (
        "StageCommunicationConfig",
        "class",
        "Configuration for inter-stage communication protocol.",
        (("protocol", "KEYWORD_ONLY", "'p2p'", "str"),),
        None,
    ),
    (
        "ValidatorConfig",
        "class",
        "Immutable configuration struct for ``Validator`` construction.",
        (
            ("registry", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, OpSchema] | None"),
            ("custom_registry", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, OpSchema] | None"),
            ("stablehlo_registry", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, OpSchema] | None"),
            ("mlir_registry", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, OpSchema] | None"),
            ("state_registry", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, OpSchema] | None"),
            ("level", "POSITIONAL_OR_KEYWORD", "ValidationLevel.WARNING", "ValidationLevel"),
            ("strict", "POSITIONAL_OR_KEYWORD", "False", "bool"),
            ("grounding_validator", "POSITIONAL_OR_KEYWORD", "None", "GroundingValidator | None"),
        ),
        None,
    ),
    (
        "VersionedOutputList",
        "class",
        "List subclass for LogicalNode.outputs tracking every mutating operation and notifying listeners.",
        (("iterable", "POSITIONAL_OR_KEYWORD", "()", "Iterable[str]"),),
        None,
    ),
    (
        "WebRTCPeerConfig",
        "class",
        "Configuration for a WebRTC mesh participant peer.",
        (
            ("peer_id", "KEYWORD_ONLY", None, "str"),
            ("device_capability", "KEYWORD_ONLY", "'webgpu'", "str"),
            ("network_transport", "KEYWORD_ONLY", "'data_channel'", "str"),
            ("ice_transport_policy", "KEYWORD_ONLY", "'all'", "str"),
        ),
        None,
    ),
    (
        "WebRTCSignalingTopology",
        "class",
        "Configuration for WebRTC mesh coordination, signaling endpoints, and buffer watermarks.",
        (
            ("signaling_url", "KEYWORD_ONLY", "'ws://localhost:8080'", "str"),
            ("ice_servers", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("high_watermark_bytes", "KEYWORD_ONLY", "1048576", "int"),
            ("low_watermark_bytes", "KEYWORD_ONLY", "262144", "int"),
            ("chunk_size_bytes", "KEYWORD_ONLY", "65536", "int"),
            ("connectivity_matrix", "KEYWORD_ONLY", "<factory>", "list[list[int]]"),
            ("peers", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.distributed.WebRTCPeerConfig]"),
        ),
        None,
    ),
    (
        "ZeroTangent",
        "class",
        "Represents a mathematically zero tangent vector with explicit shape and dtype.",
        (
            ("id", "POSITIONAL_OR_KEYWORD", None, "str"),
            ("shape", "POSITIONAL_OR_KEYWORD", "None", "ShapeMetadataType | Iterable[DimensionType]"),
            ("dtype", "POSITIONAL_OR_KEYWORD", "<DType.float32: 'float32'>", "DType | DTypeLikeProtocol | str | None"),
            ("op_type", "KEYWORD_ONLY", "''", "str"),
            ("domain", "KEYWORD_ONLY", "'ai.onnx'", "str"),
            ("version", "KEYWORD_ONLY", "1", "int"),
            (
                "attributes",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            ("inputs", "KEYWORD_ONLY", "<factory>", "list[str]"),
            ("outputs", "KEYWORD_ONLY", "<factory>", "ml_switcheroo_ir.graph.VersionedOutputList"),
            (
                "shape_metadata",
                "KEYWORD_ONLY",
                "None",
                "tuple[Annotated[int | str | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol, ml_switcheroo_ir.shapes.ast._DimensionTypePydanticAnnotation], ...] | None",
            ),
            (
                "source_ast_ref",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
            (
                "sharding",
                "KEYWORD_ONLY",
                "None",
                "Annotated[ml_switcheroo_ir.distributed.PartitionSpec | str | dict[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | None, ml_switcheroo_ir.graph._ShardingFieldPydanticAnnotation]",
            ),
            ("output_specs", "KEYWORD_ONLY", "<factory>", "list[ml_switcheroo_ir.types.TensorSpec]"),
            (
                "subgraphs",
                "KEYWORD_ONLY",
                "<factory>",
                "dict[str, Annotated[ml_switcheroo_ir.graph.LogicalGraph | Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]] | collections.abc.Mapping[str, Annotated[int | float | str | bool | bytes | NoneType | ml_switcheroo_ir.shapes.ast.SymNode | ml_switcheroo_ir.shapes.ast.SymInt | ml_switcheroo_ir.types.DType | ml_switcheroo_ir.protocols.DTypeLikeProtocol | ml_switcheroo_ir.protocols.DeviceLikeProtocol | ml_switcheroo_ir.protocols.SymbolicNodeProtocol | ml_switcheroo_ir.protocols.SymbolicIntWrapperProtocol | ml_switcheroo_ir.protocols.CustomRuleHandleProtocol | ml_switcheroo_ir.protocols.LoopOptionsProtocol | ml_switcheroo_ir.protocols.ArrayBufferProtocol | ml_switcheroo_ir.types.TensorShape | ml_switcheroo_ir.types.TensorSpec | pydantic.main.BaseModel | collections.abc.Sequence[ForwardRef('AttributeValue')] | collections.abc.Mapping[str, ForwardRef('AttributeValue')], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation], ml_switcheroo_ir.types._AttributeValuePydanticAnnotation]]",
            ),
            (
                "device",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | ml_switcheroo_ir.protocols.DeviceLikeProtocol | None, ml_switcheroo_ir.graph._DeviceFieldPydanticAnnotation]",
            ),
            (
                "stream",
                "KEYWORD_ONLY",
                "None",
                "Annotated[str | int | None, ml_switcheroo_ir.graph._StrOrIntOptionalAnnotation]",
            ),
        ),
        None,
    ),
    (
        "canonical_family_domain",
        "function",
        "Exhaustively map any ``CanonicalOpFamily`` member to its canonical ``DialectDomain``.",
        (("family", "POSITIONAL_OR_KEYWORD", None, "CanonicalOpFamily"),),
        "DialectDomain",
    ),
    (
        "canonicalize_common_op_alias",
        "function",
        "Map common frontend and autodiff operator aliases to their canonical ONNX mnemonics.",
        (("op_type", "POSITIONAL_OR_KEYWORD", None, "str"),),
        "str",
    ),
    (
        "compose_acyclic_passes",
        "function",
        "Sequentially compose ``AcyclicGraphPass`` witnesses left-to-right via ``endo_monoid()``.",
        (("passes", "VAR_POSITIONAL", None, "AcyclicGraphPass"),),
        "AcyclicGraphPass",
    ),
    (
        "compose_passes",
        "function",
        "Sequentially compose ``passes`` left-to-right (``p1`` then ``p2`` ...) via ``endo_monoid()``.",
        (("passes", "VAR_POSITIONAL", None, "GraphTransformPass"),),
        "GraphTransformPass",
    ),
    (
        "eliminate_common_subexpressions",
        "function",
        "Eliminate common subexpressions by merging structurally identical pure operations.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "eliminate_dead_nodes",
        "function",
        "Eliminate unreachable nodes, dead nested subgraph nodes, and unreferenced initializers.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "estimate_communication_volume",
        "function",
        "Calculate analytical communication volume in bytes for a collective communication node.",
        (
            ("node", "POSITIONAL_OR_KEYWORD", None, "LogicalNode"),
            ("mesh", "POSITIONAL_OR_KEYWORD", "None", "LogicalMesh | None"),
            ("symbol_bindings", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, int] | None"),
        ),
        "int",
    ),
    (
        "estimate_graph_communication_volume",
        "function",
        "Aggregate analytical communication volume across all collective operators via ``COMMUNICATION_VOLUME_MONOID``.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("symbol_bindings", "POSITIONAL_OR_KEYWORD", "None", "Mapping[str, int] | None"),
        ),
        "CommunicationVolumeReport",
    ),
    (
        "export_schemas",
        "function",
        "Export all canonical JSON Schemas and optional TypeScript definitions to a directory.",
        (
            ("out_dir", "POSITIONAL_OR_KEYWORD", None, "str | Path"),
            ("include_typescript", "POSITIONAL_OR_KEYWORD", "True", "bool"),
        ),
        "dict[str, Path]",
    ),
    (
        "export_to_python",
        "function",
        "Export a LogicalGraph into formatted, executable Python IR builder source code.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("function_name", "POSITIONAL_OR_KEYWORD", "'build_graph'", "str"),
            ("standalone", "POSITIONAL_OR_KEYWORD", "False", "bool"),
        ),
        "str",
    ),
    (
        "fixpoint_acyclic_pass",
        "function",
        "Repeat ``pass_obj`` on ``ProvenGraph[AcyclicSortedPhase]`` until stabilization or ``max_iterations``.",
        (
            ("pass_obj", "POSITIONAL_OR_KEYWORD", None, "AcyclicGraphPass"),
            ("max_iterations", "POSITIONAL_OR_KEYWORD", "16", "int"),
        ),
        "AcyclicGraphPass",
    ),
    (
        "fixpoint_graph_pass",
        "function",
        "Repeat ``pass_obj`` until ``LOGICAL_GRAPH_EQ`` stabilizes or ``max_iterations`` is reached.",
        (
            ("pass_obj", "POSITIONAL_OR_KEYWORD", None, "GraphTransformPass"),
            ("max_iterations", "POSITIONAL_OR_KEYWORD", "16", "int"),
        ),
        "GraphTransformPass",
    ),
    (
        "fold_logical_graph",
        "function",
        "Recursively fold ``node_fn`` across ``graph`` and all nested ``LogicalGraph`` subgraphs.",
        (
            ("monoid", "POSITIONAL_OR_KEYWORD", None, "Monoid[_FoldAccT]"),
            ("node_fn", "POSITIONAL_OR_KEYWORD", None, "Callable[[LogicalNode], _FoldAccT]"),
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
        ),
        "_FoldAccT",
    ),
    (
        "freeze_graph",
        "function",
        "Snapshot a mutable ``LogicalGraph`` into an immutable ``FrozenLogicalGraph``.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("ordered_node_ids", "POSITIONAL_OR_KEYWORD", "None", "Sequence[str] | None"),
        ),
        "FrozenLogicalGraph",
    ),
    (
        "generate_typescript_definitions",
        "function",
        "Generate clean, idiomatic TypeScript (.d.ts) interfaces matching IR Pydantic models.",
        (),
        "str",
    ),
    (
        "get_abstract_op",
        "function",
        "Look up a universal abstract operation in the ODL catalog.",
        (("name", "POSITIONAL_OR_KEYWORD", None, "str"),),
        "OpSchema | None",
    ),
    (
        "get_catalog_path",
        "function",
        "Resolve the filesystem path to a bundled JSON operator catalog resource.",
        (("filename", "POSITIONAL_OR_KEYWORD", None, "str"),),
        "Path",
    ),
    (
        "get_json_schema",
        "function",
        "Generate JSON Schema (Draft 2020-12) for one or all IR models.",
        (("target", "POSITIONAL_OR_KEYWORD", "'all'", "str"),),
        "dict[str, JsonValue]",
    ),
    (
        "graph_from_dict_result",
        "function",
        "Total dictionary deserializer returning ``Result[CodecError, LogicalGraph]`` with path breadcrumbs.",
        (("data", "POSITIONAL_OR_KEYWORD", None, "Mapping[str, RawGraphValue]"),),
        "Result[CodecError, LogicalGraph]",
    ),
    (
        "graph_from_json_result",
        "function",
        "Total JSON string/bytes deserializer returning ``Result[CodecError, LogicalGraph]``.",
        (("payload", "POSITIONAL_OR_KEYWORD", None, "str | bytes"),),
        "Result[CodecError, LogicalGraph]",
    ),
    (
        "is_structural_boundary_op",
        "function",
        "Return True iff ``(domain, op_type)`` denotes a canonical structural graph boundary pseudo-node.",
        (("op_type", "POSITIONAL_OR_KEYWORD", None, "str"), ("domain", "POSITIONAL_OR_KEYWORD", "'ai.onnx'", "str")),
        "bool",
    ),
    (
        "lift_acyclic_pass",
        "function",
        "Lift a DAG-preserving ``GraphTransformPass`` into an ``AcyclicGraphPass``.",
        (("pass_obj", "POSITIONAL_OR_KEYWORD", None, "GraphTransformPass"),),
        "AcyclicGraphPass",
    ),
    (
        "propagate_shapes_and_constants",
        "function",
        "Propagate statically computable tensor shapes and fold constant operations.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "prove_acyclic_sorted",
        "function",
        "Verify strict DAG acyclicity and mint a ``ProvenGraph[AcyclicSortedPhase]``.",
        (("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),),
        "Result[CyclicGraphError, ProvenGraph[AcyclicSortedPhase]]",
    ),
    (
        "prove_fully_verified",
        "function",
        "Run all 4 verification phases sequentially, minting ``ProvenGraph[FullyVerifiedPhase]``.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("validator", "POSITIONAL_OR_KEYWORD", "None", "Validator | None"),
            ("level", "POSITIONAL_OR_KEYWORD", "ValidationLevel.STRICT", "ValidationLevel"),
            ("snapshots_path", "POSITIONAL_OR_KEYWORD", "None", "SnapshotManifestType"),
        ),
        "Result[IrDomainError, ProvenGraph[FullyVerifiedPhase]]",
    ),
    (
        "prove_grounded",
        "function",
        "Audit ``graph`` against ground-truth snapshots and mint ``ProvenGraph[GroundedPhase]`` when grounded.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("snapshots_path", "POSITIONAL_OR_KEYWORD", "None", "SnapshotManifestType"),
        ),
        "Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[GroundedPhase]]",
    ),
    (
        "prove_schema_valid",
        "function",
        "Run ``Validator.validate_graph`` and mint ``ProvenGraph[SchemaValidPhase]`` if no ``ERROR`` occurs.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("validator", "POSITIONAL_OR_KEYWORD", "None", "Validator | None"),
        ),
        "Validation[NonEmpty[ValidationError], ProvenGraph[SchemaValidPhase]]",
    ),
    (
        "prove_sharding_valid",
        "function",
        "Verify SPMD sharding propagation and pipeline stage invariants, minting ``ProvenGraph[ShardingValidPhase]``.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("level", "POSITIONAL_OR_KEYWORD", "ValidationLevel.STRICT", "ValidationLevel"),
        ),
        "Validation[NonEmpty[ValidationError], ProvenGraph[ShardingValidPhase]]",
    ),
    (
        "resolve_canonical_op_domain",
        "function",
        "Deterministically resolve an operator mnemonic (or ``'domain::op'``) to ``(DialectDomain, OpName)``.",
        (("op_type", "POSITIONAL_OR_KEYWORD", None, "str"),),
        "Result[IrDomainError, tuple[DialectDomain, OpName]]",
    ),
    (
        "rewrite_logical_graph_bottom_up",
        "function",
        "Bottom-up rewrite every ``LogicalNode`` across ``graph`` and nested ``subgraphs``.",
        (
            ("rule", "POSITIONAL_OR_KEYWORD", None, "Endo[LogicalNode] | Callable[[LogicalNode], LogicalNode]"),
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            (
                "rewrite_witness",
                "KEYWORD_ONLY",
                "EndoRewrite(map_children=<function _map_node_subgraph_children>)",
                "EndoRewrite[LogicalNode]",
            ),
        ),
        "LogicalGraph",
    ),
    (
        "thaw_graph",
        "function",
        "Materialize a fresh mutable ``LogicalGraph`` from ``FrozenLogicalGraph``.",
        (("frozen", "POSITIONAL_OR_KEYWORD", None, "FrozenLogicalGraph"),),
        "LogicalGraph",
    ),
    (
        "topological_sort",
        "function",
        "Sort graph nodes by dependency order.",
        (
            ("graph", "POSITIONAL_OR_KEYWORD", None, "LogicalGraph"),
            ("strict", "POSITIONAL_OR_KEYWORD", "False", "bool"),
        ),
        "list[LogicalNode]",
    ),
    (
        "upgrade_to_fully_verified",
        "function",
        "Upgrade ``ProvenGraph[AcyclicSchemaShardingPhase]`` to ``ProvenGraph[FullyVerifiedPhase]``.",
        (
            ("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSchemaShardingPhase]"),
            ("snapshots_path", "POSITIONAL_OR_KEYWORD", "None", "SnapshotManifestType"),
        ),
        "Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[FullyVerifiedPhase]]",
    ),
    (
        "upgrade_to_schema_valid",
        "function",
        "Upgrade ``ProvenGraph[AcyclicSortedPhase]`` to cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.",
        (
            ("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicSortedPhase]"),
            ("validator", "POSITIONAL_OR_KEYWORD", "None", "Validator | None"),
        ),
        "Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicAndSchemaPhase]]",
    ),
    (
        "upgrade_to_sharding_valid",
        "function",
        "Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` to ``ProvenGraph[AcyclicSchemaShardingPhase]``.",
        (
            ("proven", "POSITIONAL_OR_KEYWORD", None, "ProvenGraph[AcyclicAndSchemaPhase]"),
            ("level", "POSITIONAL_OR_KEYWORD", "ValidationLevel.STRICT", "ValidationLevel"),
        ),
        "Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicSchemaShardingPhase]]",
    ),
)

_NON_SIGNATURE_TYPES: frozenset[str] = frozenset(
    {"CanonicalOpFamily", "DType", "DiagnosticSeverity", "IdentifierKind", "Ordering", "CyclicGraphError"}
)
_TYPES_MEMBERS: dict[str, LivePythonTarget] = get_member_dict(sw_types)


def _build_canonical_ir_fallback_refs() -> dict[str, GhostRef]:
    """Materialize static fallback `GhostRef` definitions for Tier-2 IR-only symbols.

    Returns:
        Mapping from public symbol name to canonical `GhostRef`.
    """
    refs: dict[str, GhostRef] = {}
    for sym_name, kind, doc, param_specs, ret_type in _CANONICAL_IR_ONLY_SPECS:
        params = [
            GhostParam(
                name=p_name,
                kind=ParameterKind[p_kind],
                default=p_def,
                annotation=p_ann,
            )
            for p_name, p_kind, p_def, p_ann in param_specs
        ]
        refs[sym_name] = GhostRef(
            name=sym_name,
            kind=kind,
            api_path=f"ml_switcheroo_ir.{sym_name}",
            docstring=doc,
            params=params,
            returns_type=ret_type,
        )
    return refs


_CANONICAL_IR_FALLBACK_REFS: dict[str, GhostRef] = _build_canonical_ir_fallback_refs()


def _try_load_live_ir_module() -> types.ModuleType | None:
    """Attempt to import optional `ml_switcheroo_ir` at runtime if installed.

    Returns:
        Imported `ml_switcheroo_ir` module or `None` when uninstalled.
    """
    try:
        return importlib.import_module("ml_switcheroo_ir")
    except ImportError:
        return None


class _IrSymbolKind(str, enum.Enum):
    """Closed enumeration of `ml_switcheroo_ir` runtime symbol categories."""

    CLASS = "class"
    FUNCTION = "function"
    ENUM_OR_EXCEPTION = "enum_or_exception"
    TYPE_ALIAS = "type_alias"
    CONSTANT_WITNESS = "constant_witness"


def _classify_ir_symbol(name: str, target: LivePythonTarget) -> _IrSymbolKind:
    """Classify a live `ml_switcheroo_ir` export into a closed `_IrSymbolKind` variant.

    Args:
        name: Public symbol name in `ml_switcheroo_ir`.
        target: Runtime symbol value retrieved from `ml_switcheroo_ir` or `ml_switcheroo_types`.

    Returns:
        Disjoint `_IrSymbolKind` enum member.
    """
    if typing.get_origin(target) is not None or "__supertype__" in get_member_dict(target):
        return _IrSymbolKind.TYPE_ALIAS
    if isinstance(target, enum.EnumMeta) or name in _NON_SIGNATURE_TYPES:
        return _IrSymbolKind.ENUM_OR_EXCEPTION
    if isinstance(target, type):
        return _IrSymbolKind.CLASS
    if callable(target):
        return _IrSymbolKind.FUNCTION
    return _IrSymbolKind.CONSTANT_WITNESS


def _build_ir_ghost_param(param: inspect.Parameter) -> GhostParam:
    """Convert a live `inspect.Parameter` into a `GhostParam`.

    Args:
        param: Live runtime `inspect.Parameter` descriptor.

    Returns:
        Populated `GhostParam` preserving kind, annotation, and default presence.
    """
    kind = ParameterKind[param.kind.name]
    anno: str | None = None
    if param.annotation is not inspect.Parameter.empty:
        raw_ann = param.annotation if isinstance(param.annotation, str) else str(param.annotation)
        anno = sanitize_type_str(raw_ann)

    default_str: str | None = None
    if param.default is not inspect.Parameter.empty:
        default_str = default_value_or_none(sanitize_param_default(param.default), unrepresentable_token="...")

    return GhostParam(
        name=param.name,
        kind=kind,
        default=default_str,
        annotation=anno,
    )


def _extract_summary_doc(name: str, target: LivePythonTarget, fallback_prefix: str) -> str:
    """Extract a single-line summary docstring for `target` with a deterministic fallback.

    Args:
        name: Public symbol name.
        target: Runtime symbol object.
        fallback_prefix: Prefix used when `inspect.getdoc(target)` is unavailable.

    Returns:
        Non-empty summary documentation line.
    """
    raw_doc = inspect.getdoc(target)
    if raw_doc:
        return raw_doc.splitlines()[0].strip()
    return f"{fallback_prefix} {name}."


def _inspect_ir_symbol(name: str, target: LivePythonTarget) -> GhostRef:
    """Build a `GhostRef` for a single exported `ml_switcheroo_ir` symbol.

    Args:
        name: Public symbol name in `ml_switcheroo_ir`.
        target: Runtime class, enum, protocol, type alias, constant, or function object.

    Returns:
        Constructed `GhostRef` with live parameters, return type, and docstring.
    """
    classified = _classify_ir_symbol(name, target)
    kind: str
    summary_doc: str
    params: list[GhostParam] = []
    returns_type: str | None = None

    if classified is _IrSymbolKind.CLASS:
        kind = "class"
        summary_doc = _extract_summary_doc(name, target, "IR class")
        sig = get_runtime_signature(target)
        params = [_build_ir_ghost_param(p) for p in sig.parameters.values()]
    elif classified is _IrSymbolKind.FUNCTION:
        kind = "function"
        summary_doc = _extract_summary_doc(name, target, "IR function")
        sig = get_runtime_signature(target)
        params = [_build_ir_ghost_param(p) for p in sig.parameters.values()]
        if sig.return_annotation is not inspect.Parameter.empty:
            raw_ret = sig.return_annotation if isinstance(sig.return_annotation, str) else str(sig.return_annotation)
            returns_type = sanitize_type_str(raw_ret)
    elif classified is _IrSymbolKind.ENUM_OR_EXCEPTION:
        kind = "class"
        summary_doc = _extract_summary_doc(name, target, "IR symbol")
    elif classified is _IrSymbolKind.TYPE_ALIAS:
        kind = "class"
        summary_doc = f"IR type definition {name}."
    elif classified is _IrSymbolKind.CONSTANT_WITNESS:
        kind = "class"
        summary_doc = _extract_summary_doc(name, target, "IR constant")
    else:
        typing_extensions.assert_never(classified)

    return GhostRef(
        name=name,
        kind=kind,
        api_path=f"ml_switcheroo_ir.{name}",
        docstring=summary_doc,
        params=params,
        returns_type=returns_type,
    )


def collect_api(category: SemanticTier, include_nonpublic: bool = False) -> list[GhostRef]:
    """Collect `ml_switcheroo_ir` API symbols for supported semantic tiers.

    Args:
        category: Target `SemanticTier` category.
        include_nonpublic: Whether to include private symbols (unused for canonical IR exports).

    Returns:
        List of dynamically introspected or canonical fallback `GhostRef` definitions.
    """
    del include_nonpublic
    if category not in (SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.UTIL):
        return []
    live_ir = _try_load_live_ir_module()
    live_members: dict[str, LivePythonTarget] = (
        {**_TYPES_MEMBERS, **get_member_dict(live_ir)} if live_ir is not None else dict(_TYPES_MEMBERS)
    )
    return [
        _inspect_ir_symbol(sym, live_members[sym]) if sym in live_members else _CANONICAL_IR_FALLBACK_REFS[sym]
        for sym in IR_EXPORTED_SYMBOLS
    ]


extract_ir_summary_doc = _extract_summary_doc
inspect_ir_symbol = _inspect_ir_symbol
try_load_live_ir_module = _try_load_live_ir_module

__all__ = [
    "IR_EXPORTED_SYMBOLS",
    "collect_api",
    "extract_ir_summary_doc",
    "inspect_ir_symbol",
    "try_load_live_ir_module",
]
