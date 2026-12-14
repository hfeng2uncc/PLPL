# PDBbind 36-group local path spectral features

Use Python 3.10 or later. Keep the three Python files together.

```sh
python -m pip install -r requirements.txt
python extract_features.py --pdb 1a99
```

The program reads `1a99_protein.pdb` and `1a99_ligand.mol2` from the
current directory or its `1a99/` subdirectory. Set `--data-dir` to point
to another PDBbind root. Outputs go to `1a99_features/` by default.

The implementation uses the original element-pair extractor from
`affinity_path_pll.py`. It crosses protein C, N, O, S with ligand C, N, O,
S, P, F, Cl, Br, I. Each of the 36 groups forms its own graph. The protein
pocket is 12 Å from any ligand atom.

The default settings follow the `pair36-only` sweep with upper radius 6 Å.
Thresholds are 2 to 6 Å in 0.5 Å increments. Edges can connect atoms within
or across the two partners. Different elements are oriented by elemental
electronegativity. Equal elements use the original bond-environment scores,
with bidirectional edges for equal scores. Use `--radii` to set the
threshold list.

The program evaluates local path Laplacian spectra separately at each
threshold. In the default mode it saves nine statistics per degree,
for L0 and L1, pooled by sum and mean separately for protein and ligand.
This gives 72 features per group per radius. Missing groups retain
their all-zero feature blocks. Column order follows the original pipeline.

The output includes a one-row CSV, an NPZ file with `ids`, `X` and
`names`, and a JSON record of the extraction settings.
