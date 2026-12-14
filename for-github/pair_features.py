"""Original PDBbind element-pair feature routines from affinity_path_pll.py."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from local_path_laplacian import _local_laplacian_parts


PROTEIN_ELEMENTS = ("C", "N", "O", "S")
LIGAND_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
SMALL_MOLECULE_ELEMENTS = LIGAND_ELEMENTS + ("H",)
# Use the values from the published PDFL-Score implementation.
ELECTRONEGATIVITY = dict(zip(LIGAND_ELEMENTS, (255, 304, 350, 258, 219, 398, 316, 296, 266)))
GROUPS = [(side, element) for side, elements in (
    ("protein", PROTEIN_ELEMENTS), ("ligand", LIGAND_ELEMENTS)
) for element in elements]
SPECTRAL_STATS = ("betti", "count", "min", "max", "mean", "std", "sum", "median", "sum_sq")
ELEMENT_PAIRS = tuple(product(PROTEIN_ELEMENTS, LIGAND_ELEMENTS))
PAIR_POOLS = ("sum", "mean")
DISTANCE_SHELLS = ("le4", "gt4_le6", "gt6")
SHELL_STATS = ("atom_count", "L0_mean_degree", "L1_mean_betti", "L1_mean_positive_mean")
POCKET_RADIUS = 12.0
DEFAULT_RADII = tuple(i / 2 for i in range(4, 13))


@dataclass(frozen=True)
class Atoms:
    coordinates: np.ndarray
    elements: tuple[str, ...]
    bond_scores: tuple[int, ...]
    all_coordinates: np.ndarray | None = None


def read_atoms(path, allowed_elements):
    """Read coordinates and score the supported heavy-atom bond environment."""
    from rdkit import Chem

    if path.suffix == ".pdb":
        # Match the original PLL's protein ATOM selection. RDKit infers bonds
        # from the PDB structure, including across the pocket boundary.
        lines = []
        with path.open() as source:
            for line in source:
                if line.startswith("ENDMDL"):
                    break
                if line.startswith(("ATOM  ", "TER", "CONECT")):
                    lines.append(line)
        molecule = Chem.MolFromPDBBlock("".join(lines), sanitize=False, removeHs=False)
    else:
        molecule = Chem.MolFromMol2File(str(path), sanitize=False, removeHs=False)
        if molecule is None and path.name.endswith("_ligand.mol2"):
            sdf = path.with_suffix(".sdf")
            if sdf.exists():
                supplier = Chem.SDMolSupplier(str(sdf), sanitize=False, removeHs=False)
                molecule = supplier[0] if len(supplier) else None
    if molecule is None or not molecule.GetNumConformers():
        raise ValueError(f"Could not read atom coordinates from {path}")

    positions = molecule.GetConformer().GetPositions()
    electronegativity = (ELECTRONEGATIVITY | {"H": 220}
                        if "H" in allowed_elements else ELECTRONEGATIVITY)
    indices, elements, scores = [], [], []
    for atom in molecule.GetAtoms():
        element = atom.GetSymbol()
        if element in allowed_elements:
            indices.append(atom.GetIdx())
            elements.append(element)
            scores.append(sum(electronegativity.get(neighbor.GetSymbol(), 0)
                              for neighbor in atom.GetNeighbors()))
    if not indices:
        raise ValueError(f"No supported atoms in {path}")
    return Atoms(positions[indices], tuple(elements), tuple(scores), positions)


def orient_contact(p, ligand, p_element, l_element, p_score, l_score):
    if p_element != l_element:
        p_score = 220 if p_element == "H" else ELECTRONEGATIVITY[p_element]
        l_score = 220 if l_element == "H" else ELECTRONEGATIVITY[l_element]
    if p_score < l_score:
        return p, ligand
    if p_score > l_score:
        return ligand, p
    return None


def numerical_spectra(vertices, edges, vertex):
    _, basis, boundary, down, up = _local_laplacian_parts(vertices, edges, vertex, True)
    values0 = np.array([float((boundary * boundary.T)[0, 0])])
    values1 = np.linalg.eigvalsh(np.asarray((down + up).tolist(), dtype=float)
                                 .reshape(len(basis), len(basis)))
    return values0, values1


def spectral_statistics(values):
    tolerance = max(values.size, 1) * np.finfo(float).eps * max(
        1.0, float(np.max(np.abs(values), initial=0.0))
    )
    if np.any(values < -tolerance):
        raise ArithmeticError("Local path Laplacian spectrum is not positive semidefinite")
    positive = values[values > tolerance]
    stats = [values.size - positive.size, positive.size]
    if positive.size:
        stats.extend((positive.min(), positive.max(), positive.mean(), positive.std(),
                      positive.sum(), np.median(positive), positive @ positive))
    else:
        stats.extend([0.0] * (len(SPECTRAL_STATS) - len(stats)))
    return np.asarray(stats, dtype=float)


def pair_feature_names(radii, tie_edges="skip", cross_only=False):
    prefix = "pair12_bidir" if tie_edges == "bidirectional" else "pair12"
    sides = ("protein", "ligand", "joint") if cross_only else ("protein", "ligand")
    if cross_only:
        prefix = f"cross_{prefix}"
    return np.asarray([
        f"{prefix}_r{radius}_{p_element}-{l_element}_{side}_{pool}_L{degree}_{stat}"
        for radius in radii for p_element, l_element in ELEMENT_PAIRS
        for side in sides for pool in PAIR_POOLS
        for degree in (0, 1) for stat in SPECTRAL_STATS
    ])


def pair_graph_edges(coordinates, elements, scores, max_radius, tie_edges="skip",
                     cross_boundary=None):
    if cross_boundary is None:
        pairs = cKDTree(coordinates).query_pairs(max_radius, output_type="ndarray")
    else:
        contacts = cKDTree(coordinates[:cross_boundary]).query_ball_tree(
            cKDTree(coordinates[cross_boundary:]), max_radius
        )
        pairs = ((i, cross_boundary + j) for i, neighbors in enumerate(contacts)
                 for j in neighbors)
    directed = []
    for i, j in pairs:
        edge = orient_contact(i, j, elements[i], elements[j], scores[i], scores[j])
        distance = np.linalg.norm(coordinates[i] - coordinates[j])
        if edge is not None:
            directed.append((distance, edge))
        elif tie_edges == "bidirectional":
            directed.extend(((distance, (i, j)), (distance, (j, i))))
    return sorted(directed)


def atom_spectral_rows(adjacency, outgoing):
    isolated = np.concatenate((spectral_statistics(np.zeros(1)), np.zeros(len(SPECTRAL_STATS))))
    atom_rows = []
    for center, neighbors in enumerate(adjacency):
        if not neighbors:
            atom_rows.append(isolated)
            continue
        ball = {center} | neighbors
        for neighbor in neighbors:
            ball.update(adjacency[neighbor])
        edges = [(u, v) for u in ball for v in outgoing[u] if v in ball]
        atom_rows.append(np.concatenate([
            spectral_statistics(values) for values in numerical_spectra(ball, edges, center)
        ]))
    return np.stack(atom_rows)


def pooled_pair_spectra(adjacency, outgoing, protein_size, cross_only=False, shell_ids=None):
    rows = atom_spectral_rows(adjacency, outgoing)
    if shell_ids is not None:
        result = np.zeros((2, len(DISTANCE_SHELLS), len(SHELL_STATS)))
        columns = [SPECTRAL_STATS.index("sum"), len(SPECTRAL_STATS) + SPECTRAL_STATS.index("betti"),
                   len(SPECTRAL_STATS) + SPECTRAL_STATS.index("mean")]
        for side, bounds in enumerate((slice(None, protein_size), slice(protein_size, None))):
            for shell in range(len(DISTANCE_SHELLS)):
                layer = rows[bounds][shell_ids[bounds] == shell]
                result[side, shell, 0] = len(layer)
                if len(layer):
                    result[side, shell, 1:] = layer[:, columns].mean(axis=0)
        return result.ravel()
    groups = [rows[:protein_size], rows[protein_size:]]
    if cross_only:
        groups.append(rows)
    return np.concatenate([
        statistic(side, axis=0)
        for side in groups
        for statistic in (np.sum, np.mean)
    ])


def element_pair_features(protein, ligand, radii, tie_edges="skip", cross_only=False,
                          distance_shells=False):
    centers = ligand.coordinates if ligand.all_coordinates is None else ligand.all_coordinates
    distances, _ = cKDTree(centers).query(protein.coordinates)
    pocket = np.flatnonzero(distances <= POCKET_RADIUS)
    offset = len(protein.elements)
    positions = np.concatenate((protein.coordinates, ligand.coordinates))
    elements = protein.elements + ligand.elements
    scores = protein.bond_scores + ligand.bond_scores
    protein_groups = {e: [i for i in pocket if elements[i] == e] for e in PROTEIN_ELEMENTS}
    ligand_groups = {e: [i for i in range(offset, len(elements)) if elements[i] == e]
                     for e in LIGAND_ELEMENTS}
    block_size = (3 if cross_only else 2) * len(PAIR_POOLS) * 2 * len(SPECTRAL_STATS)
    if distance_shells:
        p_distances = cKDTree(ligand.coordinates).query(protein.coordinates)[0]
        l_distances = cKDTree(protein.coordinates).query(ligand.coordinates)[0]
        shell_ids = np.searchsorted([4.0, 6.0], np.concatenate((p_distances, l_distances)))
        block_size = 2 * len(DISTANCE_SHELLS) * len(SHELL_STATS)
    features = np.zeros((len(radii), len(ELEMENT_PAIRS), block_size))
    scale_order = sorted(enumerate(radii), key=lambda item: item[1])

    for channel, (p_element, l_element) in enumerate(ELEMENT_PAIRS):
        p_ids = protein_groups[p_element]
        l_ids = ligand_groups[l_element]
        if not p_ids or not l_ids:
            continue
        ids = p_ids + l_ids
        channel_shells = shell_ids[ids] if distance_shells else None
        candidates = pair_graph_edges(positions[ids], [elements[i] for i in ids],
                                      [scores[i] for i in ids], scale_order[-1][1], tie_edges,
                                      cross_boundary=len(p_ids) if cross_only else None)
        adjacency = [set() for _ in ids]
        outgoing = [set() for _ in ids]
        cursor = 0
        pooled = None
        for scale, radius in scale_order:
            previous = cursor
            while cursor < len(candidates) and candidates[cursor][0] <= radius:
                u, v = candidates[cursor][1]
                adjacency[u].add(v)
                adjacency[v].add(u)
                outgoing[u].add(v)
                cursor += 1
            if pooled is None or cursor != previous:
                pooled = pooled_pair_spectra(adjacency, outgoing, len(p_ids), cross_only,
                                             channel_shells)
            features[scale, channel] = pooled
    return features.ravel()

