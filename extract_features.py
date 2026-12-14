"""Export the original PDBbind 36-group local path spectral feature vector."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pair_features import (
    DEFAULT_RADII, ELEMENT_PAIRS, LIGAND_ELEMENTS, POCKET_RADIUS,
    PROTEIN_ELEMENTS, element_pair_features, pair_feature_names, read_atoms,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", required=True, help="Four-character PDB ID")
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--radii", type=float, nargs="+", default=DEFAULT_RADII)
    parser.add_argument("--tie-edges", choices=("skip", "bidirectional"),
                        default="bidirectional")
    parser.add_argument("--cross-only", action="store_true")
    args = parser.parse_args()
    pdb_id = args.pdb.lower()
    if len(pdb_id) != 4 or not pdb_id.isascii() or not pdb_id.isalnum():
        parser.error("--pdb must be a four-character PDB ID")
    radii = args.radii
    if any(not np.isfinite(r) or r <= 0 for r in radii) or len(set(radii)) != len(radii):
        parser.error("--radii requires distinct finite positive distances")
    for directory in (args.data_dir / pdb_id, args.data_dir):
        protein_path = directory / f"{pdb_id}_protein.pdb"
        ligand_path = directory / f"{pdb_id}_ligand.mol2"
        if protein_path.is_file() and ligand_path.is_file():
            break
    else:
        parser.error(f"Cannot find both input files for {pdb_id} under {args.data_dir}")
    try:
        protein = read_atoms(protein_path, PROTEIN_ELEMENTS)
        ligand = read_atoms(ligand_path, LIGAND_ELEMENTS)
        vector = element_pair_features(protein, ligand, radii, args.tie_edges, args.cross_only)
        names = pair_feature_names(radii, args.tie_edges, args.cross_only)
    except (ValueError, OSError, ArithmeticError) as error:
        parser.error(str(error))
    output = args.output or Path(f"{pdb_id}_features")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "features.npz", X=vector[None, :],
                        ids=np.array([pdb_id]), names=names)
    with (output / "features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pdb_id", *names])
        writer.writerow([pdb_id, *vector])
    metadata = dict(pdb_id=pdb_id, radii_A=list(radii), pocket_radius_A=POCKET_RADIUS,
                    atom_groups=ELEMENT_PAIRS, tie_edges=args.tie_edges, cross_only=args.cross_only)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {len(vector)} features for {pdb_id} to {output}")


if __name__ == "__main__":
    main()
