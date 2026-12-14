"""Exact degree-0/1 local path Laplacians with the manuscript's quotient metric.

Requires Python >= 3.10 and SymPy >= 1.12. NetworkX is optional.
See README.md for the mathematical construction and examples.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Hashable, Iterable
import sympy as sp


@dataclass(frozen=True)
class DegreeResult:
    """A Laplacian in the displayed orthonormal basis and its exact spectrum."""

    degree: int
    basis: tuple[tuple[Hashable, ...], ...]
    laplacian: sp.ImmutableMatrix
    characteristic_polynomial: sp.Poly
    # Distinct eigenvalues, in increasing order, paired with multiplicities.
    eigenvalues: tuple[tuple[sp.Expr, int], ...]
    betti: int
    smallest_positive_eigenvalue: sp.Expr | None

    def to_dict(self, digits: int | None = 6) -> dict[str, Any]:
        """Serialize eigenvalues to fixed decimals; digits=None retains exact expressions."""
        return {
            "degree": self.degree,
            "basis": [list(path) for path in self.basis],
            "laplacian": _matrix_dict(self.laplacian),
            "characteristic_polynomial": str(self.characteristic_polynomial.as_expr()),
            "eigenvalues": [
                {"value": format_eigenvalue(value, digits), "multiplicity": multiplicity}
                for value, multiplicity in self.eigenvalues
            ],
            "betti": self.betti,
            "smallest_positive_eigenvalue": format_eigenvalue(self.smallest_positive_eigenvalue, digits),
        }


@dataclass(frozen=True)
class LocalLaplacianResult:
    vertex: Hashable
    neighborhood_vertices: tuple[Hashable, ...]
    degree0: DegreeResult
    degree1: DegreeResult
    boundary1: sp.ImmutableMatrix
    L1_down: sp.ImmutableMatrix
    L1_up: sp.ImmutableMatrix

    def __getitem__(self, degree: int) -> DegreeResult:
        if degree == 0:
            return self.degree0
        if degree == 1:
            return self.degree1
        raise IndexError("Only degrees 0 and 1 are computed.")

    @property
    def L0(self) -> sp.ImmutableMatrix:
        return self.degree0.laplacian

    @property
    def L1(self) -> sp.ImmutableMatrix:
        return self.degree1.laplacian

    def to_dict(self, digits: int | None = 6) -> dict[str, Any]:
        """JSON-compatible when vertex labels are JSON-compatible."""
        return {
            "vertex": self.vertex,
            "neighborhood_vertices": list(self.neighborhood_vertices),
            "boundary1": _matrix_dict(self.boundary1),
            "L1_down": _matrix_dict(self.L1_down),
            "L1_up": _matrix_dict(self.L1_up),
            "degree0": self.degree0.to_dict(digits),
            "degree1": self.degree1.to_dict(digits),
        }


def _matrix_dict(matrix: sp.MatrixBase) -> dict[str, Any]:
    # Keep the shape explicitly: the isolated-vertex case has a 0 x 0 L1.
    return {
        "shape": list(matrix.shape),
        "entries": [[str(value) for value in row] for row in matrix.tolist()],
    }


def _analyze(
    degree: int, basis: tuple[tuple[Hashable, ...], ...], matrix: sp.MatrixBase
) -> DegreeResult:
    polynomial = sp.Poly(matrix.charpoly(sp.Symbol("lambda")).as_expr(),
                         sp.Symbol("lambda"), domain=sp.QQ)
    # real_roots orders roots by certified real-root isolation, not by floats.
    # Rational/quadratic answers are simplified; other roots remain CRootOf.
    roots = tuple((root, int(multiplicity)) for root, multiplicity in
                  polynomial.real_roots(multiple=False, radicals=True))
    if sum(multiplicity for _, multiplicity in roots) != matrix.rows:
        raise ArithmeticError("The symmetric rational Laplacian must have a real spectrum.")
    betti = sum(multiplicity for value, multiplicity in roots if value == 0)
    # All eigenvalues are nonnegative by construction, so the first nonzero
    # root is the smallest positive root, with no numerical zero tolerance.
    smallest = next((value for value, _ in roots if value != 0), None)
    return DegreeResult(degree, basis, sp.ImmutableMatrix(matrix), polynomial,
                        roots, betti, smallest)


def _normalize_graph(
    vertices: Iterable[Hashable], edges: Iterable[Iterable[Hashable]], directed: bool
) -> tuple[tuple[Hashable, ...], tuple[tuple[Hashable, Hashable], ...]]:
    if not isinstance(directed, bool):
        raise ValueError("directed must be true or false.")
    vertices = tuple(vertices)
    try:
        vertex_set = set(vertices)
    except TypeError as exc:
        raise ValueError("Vertex labels must be hashable (e.g. strings or integers).") from exc
    if not vertices:
        raise ValueError("The vertex set must be nonempty.")
    if len(vertex_set) != len(vertices):
        raise ValueError("Vertex labels must be distinct.")
    ordered_edges: dict[tuple[Hashable, Hashable], None] = {}
    for edge in edges:
        if isinstance(edge, (str, bytes)):
            raise ValueError("Each edge must be a pair of vertex labels, not a string.")
        try:
            a, b = edge
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Each edge must have exactly two endpoints: {edge!r}.") from exc
        try:
            valid = a in vertex_set and b in vertex_set
        except TypeError as exc:
            raise ValueError("Edge endpoints must be hashable vertex labels.") from exc
        if not valid:
            raise ValueError(f"Edge {(a, b)!r} has an endpoint outside the vertex set.")
        if a == b:
            raise ValueError(f"Self-loops are excluded by the manuscript: {(a, b)!r}.")
        ordered_edges[a, b] = None
        if not directed:
            ordered_edges[b, a] = None
    return vertices, tuple(ordered_edges)


def _add_outer(matrix: sp.MutableDenseMatrix, vector: dict[int, int], scale: sp.Expr) -> None:
    for i, a in vector.items():
        for j, b in vector.items():
            matrix[i, j] += scale * a * b


def compute_local_laplacians(
    vertices: Iterable[Hashable],
    edges: Iterable[Iterable[Hashable]],
    vertex: Hashable,
    *,
    directed: bool = True,
) -> LocalLaplacianResult:
    """Compute exact L0, L1, local Betti numbers and smallest positive roots.

    Edges are ordered pairs a -> b. Repeated pairs are collapsed. Loops are
    rejected; opposite edges and cycles are allowed. With directed=False,
    every undirected edge is replaced by the two opposite directed edges.
    All elementary allowed paths have norm 1; edge weights are not used.

    Q0 has the orthonormal basis ([e_vertex],). Q1 has the orthonormal basis
    of incident directed edges, in their input order. Ordinary (unreduced)
    homology is used. If no positive eigenvalue exists, its value is None.

    Only the induced ball of undirected radius 2 is needed. The upper term
    is computed from exact endpoint-block projectors on Omega_2, including
    the contributions of paths avoiding vertex to the quotient metric.
    """
    ball_vertices, edge_basis, boundary1, down, up = _local_laplacian_parts(
        vertices, edges, vertex, directed
    )
    return LocalLaplacianResult(
        vertex=vertex,
        neighborhood_vertices=ball_vertices,
        degree0=_analyze(0, ((vertex,),), boundary1 * boundary1.T),
        degree1=_analyze(1, edge_basis, down + up),
        boundary1=sp.ImmutableMatrix(boundary1),
        L1_down=sp.ImmutableMatrix(down),
        L1_up=sp.ImmutableMatrix(up),
    )


def _local_laplacian_parts(vertices, edges, vertex, directed):
    """Assemble the exact matrices shared by the symbolic and numerical spectra."""
    vertices, edges = _normalize_graph(vertices, edges, directed)
    try:
        marked_exists = vertex in set(vertices)
    except TypeError as exc:
        raise ValueError("The marked vertex must be a hashable vertex label.") from exc
    if not marked_exists:
        raise ValueError(f"The marked vertex {vertex!r} is not in the graph.")

    adjacency: dict[Hashable, set[Hashable]] = {v: set() for v in vertices}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    ball = {vertex}
    frontier = {vertex}
    for _ in range(2):
        frontier = {w for v in frontier for w in adjacency[v]} - ball
        ball.update(frontier)
    ball_vertices = tuple(v for v in vertices if v in ball)
    ball_edges = tuple((a, b) for a, b in edges if a in ball and b in ball)
    edge_set = set(ball_edges)
    successors: dict[Hashable, list[Hashable]] = {v: [] for v in ball_vertices}
    for a, b in ball_edges:
        successors[a].append(b)

    edge_basis = tuple(edge for edge in ball_edges if vertex in edge)
    edge_index = {edge: i for i, edge in enumerate(edge_basis)}
    size = len(edge_basis)
    boundary1 = sp.zeros(1, size)
    for i, (a, b) in enumerate(edge_basis):
        boundary1[0, i] = int(b == vertex) - int(a == vertex)
    down = boundary1.T * boundary1
    up = sp.zeros(size, size)

    # In degree 2, the only possibly forbidden regular face of (a,b,c)
    # is (a,c). Its endpoint block has projector I - 11^T/k. If a == c,
    # that face is nonregular and is ZERO, so the projector is I instead.
    block_sizes: dict[tuple[Hashable, Hashable], int] = defaultdict(int)
    block_sums: dict[tuple[Hashable, Hashable], dict[int, int]] = {}
    for a, b in ball_edges:
        for c in successors[b]:
            column: dict[int, int] = {}
            for edge, sign in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
                if edge in edge_index:
                    row = edge_index[edge]
                    column[row] = column.get(row, 0) + sign
            _add_outer(up, column, sp.S.One)
            if a != c and (a, c) not in edge_set:
                key = (a, c)
                # Count ALL paths in the block, also those avoiding vertex.
                block_sizes[key] += 1
                total = block_sums.setdefault(key, {})
                for row, value in column.items():
                    total[row] = total.get(row, 0) + value
    for key, total in block_sums.items():
        _add_outer(up, total, -sp.Rational(1, block_sizes[key]))

    return ball_vertices, edge_basis, boundary1, down, up


def from_networkx(graph: Any, vertex: Hashable) -> LocalLaplacianResult:
    """Accept a NetworkX DiGraph or Graph without requiring NetworkX to import.

    Graph is interpreted as a symmetric digraph. Node/edge attributes,
    including weights, do not enter the manuscript's unweighted definition.
    MultiGraph and MultiDiGraph are rejected.
    """
    if graph.is_multigraph():
        raise ValueError("Use a simple Graph or DiGraph, not a multigraph.")
    return compute_local_laplacians(graph.nodes, graph.edges, vertex,
                                   directed=graph.is_directed())


def format_eigenvalue(value: sp.Expr | None, digits: int | None = 6) -> str | None:
    """Round for display only, retaining trailing zeros and None for absence.

    digits counts decimal places, not significant figures. Use None for
    the original exact expression. Higher working precision avoids a
    conversion through machine-precision floats before formatting.
    """
    if digits is not None and (not isinstance(digits, int) or digits < 0):
        raise ValueError("digits must be a nonnegative integer or None.")
    if value is None:
        return None
    if digits is None:
        return str(value)
    return format(sp.N(value, max(30, digits + 20)), f".{digits}f")


def format_result(result: LocalLaplacianResult, digits: int | None = 6) -> str:
    precision = "exact" if digits is None else f"{digits} decimal places"
    lines = [f"Marked vertex: {result.vertex!r}",
             "Convention: regular paths, ordinary homology, quotient inner product."]
    for degree in (0, 1):
        item = result[degree]
        spectrum = ", ".join(f"({format_eigenvalue(value, digits)}, {multiplicity})"
                             for value, multiplicity in item.eigenvalues)
        smallest = format_eigenvalue(item.smallest_positive_eigenvalue, digits)
        lines.extend([
            "", f"Degree {degree}", f"Orthonormal basis: {item.basis!r}",
            f"L{degree} = {item.laplacian}",
            f"Local Betti number: {item.betti}",
            f"Spectrum ({precision}; eigenvalue, multiplicity): [{spectrum}]",
            "Characteristic polynomial: " + str(item.characteristic_polynomial.as_expr()),
            f"Smallest positive eigenvalue ({precision}): " + (
                smallest if smallest is not None else "None (does not exist)"
            ),
        ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help="JSON file with vertices, edges and vertex.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--output", type=Path, help="Write the result as UTF-8 instead of printing.")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--digits", type=int, default=6,
                           help="Decimal places for eigenvalues in text and JSON; default 6.")
    precision.add_argument("--exact", action="store_true", help="Display exact eigenvalue expressions.")
    args = parser.parse_args(argv)
    if args.digits < 0:
        parser.error("--digits must be nonnegative.")
    try:
        data = json.loads(args.graph.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("The JSON document must be an object.")
        for key in ("vertices", "edges", "vertex"):
            if key not in data:
                raise ValueError(f"Missing required JSON field: {key}.")
        result = compute_local_laplacians(data["vertices"], data["edges"], data["vertex"],
                                         directed=data.get("directed", True))
        digits = None if args.exact else args.digits
        output = (json.dumps(result.to_dict(digits), ensure_ascii=False, indent=2)
                  if args.format == "json" else format_result(result, digits))
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
