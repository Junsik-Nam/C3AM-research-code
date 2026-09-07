# C3AM DGCNN Preprocessing

This folder contains the preprocessing code used to convert STEP-based CAD
models into PyTorch Geometric graph objects for DGCNN training.

## Files

- `feature_extraction.py` — extracts geometric and topological attributes
  from B-rep faces and edges.
- `graph_conversion.py` — converts a NetworkX adjacency-attributed graph
  (AAG) into a `torch_geometric.data.Data` object.
- `build_dataset.py` — processes STEP models and corresponding face labels
  and saves a processed `.pt` dataset.

## Processing flow

```text
STEP model
    ↓
OpenCascade B-rep parsing
    ↓
Face and edge feature extraction
    ↓
Adjacency-attributed graph (AAG)
    ↓
PyTorch Geometric Data
    ↓
Processed .pt dataset
    ↓
DGCNN training
```


## Additional dependency

The STEP/B-rep preprocessing code requires `pythonocc-core` (OpenCascade
Python bindings). It is typically installed from conda-forge:

```bash
conda install -c conda-forge pythonocc-core
```

The package is therefore not listed in the pip-only `requirements.txt`.
For a fully archival release, record the exact tested environment/version.

## Node features

Each face node contains:

- 25 UV samples (5 × 5)
- 7 attributes per UV sample:
  - X, Y, Z coordinates
  - Nx, Ny, Nz surface-normal components
  - trimming-state indicator
- surface type (`F-type`)
- face area (`F-area`)
- boundary-loop count (`F-loop`)
- adjacency count (`F-adj`)

This results in a 179-dimensional node feature vector
(25 × 7 + 4 = 179).

## Edge features

Each graph edge contains:

- curve type (`E-type`)
- edge length (`E-len`)
- convexity (`E-conv`)
- dihedral angle (`E-ang`)
- sampled 6D edge descriptors:
  `[X, Y, Z, Tx, Ty, Tz]`

## Dataset generation

Example for the training split:

```bash
python build_dataset.py \
    --step_dir ../data/step/train \
    --label_dir ../data/label/train \
    --output ../data/processed/train_data.pt \
    --log ../data/processed/train_processing.log
```

Repeat the same procedure for validation and test splits.

## Label input

`build_dataset.py` accepts either a JSON list of integer face labels:

```json
[0, 0, 3, 3, 7]
```

or an object containing a `labels` list:

```json
{
  "labels": [0, 0, 3, 3, 7]
}
```

The integer class definitions used by the DGCNN are provided in
`../data/class_mapping.json`.

## Face-order consistency

Face labels must follow the same face ordering used during STEP traversal.
The preprocessing script verifies that the number of labels matches the
number of graph nodes. The dataset release should preserve the same
face-order convention used to generate the reported experiments.
