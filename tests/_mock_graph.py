"""Lightweight protocol-conforming graph test fixtures for `ground_proven_graph` verification."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ml_switcheroo_types.identifiers import NodeId
from ml_switcheroo_types.phases import AcyclicSortedPhase, GroundedPhase
from ml_switcheroo_types.protocols import (
    GraphLikeProtocol,
    GraphNodeLikeProtocol,
    ProvenGraphLikeProtocol,
    SubgraphLikeProtocol,
)
from ml_switcheroo_types.types import AttributeValue, TensorSpec

_PhaseT_co = typing.TypeVar("_PhaseT_co", covariant=True)


@dataclass(frozen=True)
class MockEdge:
    """Directed edge between two `MockGraphNode` identifiers."""

    source: str
    target: str


@dataclass(frozen=True)
class MockGraphNode:
    """Protocol-conforming computation graph node test fixture."""

    id: str
    op_type: str = ""
    domain: str = "ai.onnx"
    inputs: Sequence[str] = ()
    outputs: Sequence[str] = ()
    output_specs: Sequence[TensorSpec] = ()
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict)
    subgraphs: Mapping[str, SubgraphLikeProtocol | GraphLikeProtocol | AttributeValue] = field(default_factory=dict)


@dataclass(frozen=True)
class MockGraph:
    """Protocol-conforming computation graph test fixture."""

    name: str
    nodes: Mapping[str, GraphNodeLikeProtocol]
    input_specs: Mapping[str, TensorSpec] = field(default_factory=dict)
    sorted_nodes: Sequence[GraphNodeLikeProtocol] | None = None


@dataclass(frozen=True)
class MockProvenGraph(typing.Generic[_PhaseT_co]):
    """Covariant `ProvenGraphLikeProtocol` witness test fixture."""

    graph: MockGraph
    ordered_node_ids: tuple[NodeId, ...]

    def thaw(self) -> GraphLikeProtocol:
        """Return the underlying `MockGraph` view.

        Returns:
            `GraphLikeProtocol` view of the proven graph.
        """
        return self.graph

    def as_grounded(self) -> ProvenGraphLikeProtocol[GroundedPhase]:
        """Mint a `GroundedPhase` witness sharing the underlying graph and ordering.

        Returns:
            `MockProvenGraph[GroundedPhase]` witness.
        """
        return MockProvenGraph(graph=self.graph, ordered_node_ids=self.ordered_node_ids)


def make_mock_graph(
    name: str,
    nodes: Sequence[MockGraphNode],
    edges: Sequence[MockEdge] = (),
    input_specs: Mapping[str, TensorSpec] | None = None,
    sorted_nodes: Sequence[MockGraphNode] | None = None,
) -> MockGraph:
    """Construct a `MockGraph` wiring any `edges` into target node `inputs`.

    Args:
        name: Graph identifier string.
        nodes: Ordered sequence of `MockGraphNode` definitions.
        edges: Optional explicit directed edges to append to target node inputs.
        input_specs: Optional graph input `TensorSpec` mapping.
        sorted_nodes: Optional explicit sorted node sequence.

    Returns:
        Constructed `MockGraph` satisfying `GraphLikeProtocol`.
    """
    incoming_by_target: dict[str, list[str]] = {}
    for edge in edges:
        incoming_by_target.setdefault(edge.target, []).append(edge.source)

    wired_nodes: dict[str, GraphNodeLikeProtocol] = {}
    for node in nodes:
        merged_inputs = list(node.inputs)
        for src in incoming_by_target.get(node.id, ()):
            if src not in merged_inputs:
                merged_inputs.append(src)
        wired_nodes[node.id] = MockGraphNode(
            id=node.id,
            op_type=node.op_type,
            domain=node.domain,
            inputs=tuple(merged_inputs),
            outputs=tuple(node.outputs),
            output_specs=tuple(node.output_specs),
            attributes=dict(node.attributes),
            subgraphs=dict(node.subgraphs),
        )
    return MockGraph(
        name=name,
        nodes=wired_nodes,
        input_specs=dict(input_specs) if input_specs is not None else {},
        sorted_nodes=tuple(sorted_nodes) if sorted_nodes is not None else None,
    )


def make_mock_proven_graph(
    name: str,
    nodes: Sequence[MockGraphNode],
    edges: Sequence[MockEdge] = (),
    input_specs: Mapping[str, TensorSpec] | None = None,
    sorted_nodes: Sequence[MockGraphNode] | None = None,
) -> MockProvenGraph[AcyclicSortedPhase]:
    """Construct an `AcyclicSortedPhase` `MockProvenGraph` preserving `nodes` ordering.

    Args:
        name: Graph identifier string.
        nodes: Topologically ordered sequence of `MockGraphNode` definitions.
        edges: Optional explicit directed edges.
        input_specs: Optional graph input `TensorSpec` mapping.
        sorted_nodes: Optional explicit sorted node sequence.

    Returns:
        `MockProvenGraph[AcyclicSortedPhase]` satisfying `ProvenGraphLikeProtocol`.
    """
    graph = make_mock_graph(
        name=name,
        nodes=nodes,
        edges=edges,
        input_specs=input_specs,
        sorted_nodes=sorted_nodes,
    )
    ordered_ids = tuple(NodeId(n.id) for n in nodes)
    return MockProvenGraph(graph=graph, ordered_node_ids=ordered_ids)
