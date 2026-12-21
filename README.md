# C3AM Reproducibility Repository

This repository provides the non-proprietary components used to reproduce
the DGCNN machining-feature recognition workflow reported in the C3AM study,
together with the released knowledge-graph ontology and a small representative
example graph.

<p align="center">
  <img src="assets/c3am-framework.png" alt="C3AM Framework Overview" width="100%">
</p>

<p align="center">
  <em>Overview of the C³AM framework for conversational CAD/CAM automation.</em>
</p>

## Repository structure

```text
C3AM-Reproducibility/
├── README.md
├── requirements.txt
├── .gitignore
├── preprocessing/
│   ├── README.md
│   ├── feature_extraction.py
│   ├── graph_conversion.py
│   └── build_dataset.py
├── dgcnn/
│   ├── README.md
│   ├── model.py
│   ├── metrics.py
│   ├── evaluate.py
│   ├── train.py
│   └── inference.py
├── data/
│   ├── class_mapping.json
│   └── processed/
└── knowledge_graph/
    ├── README.md
    ├── ontology.ttl
    └── example_graph.ttl
```

## Reproducibility workflow

```text
STEP CAD model
    ↓
Geometry/topology feature extraction
    ↓
Adjacency-attributed graph (AAG)
    ↓
PyTorch Geometric dataset
    ↓
Four-layer DGCNN training
    ↓
Inference and evaluation
```

The DGCNN implementation corresponds to the four-layer configuration
reported as the best-performing network in Table 4 of the manuscript.

## Publicly released components

- CAD-to-graph preprocessing code
- DGCNN model definition
- DGCNN training and inference code
- Evaluation metrics and utilities
- Machining-feature class mapping
- Knowledge-graph ontology/schema
- A small representative example graph showing machining features,
  operations, tools, and cutting conditions

## Knowledge graph

The public knowledge-graph release is intentionally separated into:

- `knowledge_graph/ontology.ttl`: schema-level definitions, including classes,
  properties, subclass relations, domains, and ranges.
- `knowledge_graph/example_graph.ttl`: a small representative subset of
  instance data that demonstrates how the ontology is used.

The example graph is not a complete dump of the knowledge base.

## Excluded components

Commercial CAM software-dependent automation components are not included
because they depend on proprietary software and licensing.

## Dependencies

Install the Python packages listed in `requirements.txt`. The STEP
preprocessing code also requires `pythonocc-core` / OpenCascade bindings.
Because `pythonocc-core` is typically distributed through conda-forge rather
than PyPI, install it separately in the preprocessing environment, for example:

```bash
conda install -c conda-forge pythonocc-core
```

For an archival release, record the exact package versions and operating
system used for the reported experiments in a release note or environment file.

## Documentation

See `preprocessing/README.md` for CAD-to-graph preprocessing instructions,
`dgcnn/README.md` for DGCNN training and inference instructions, and
`knowledge_graph/README.md` for the knowledge-graph release structure.

## License

The source code in this repository is released under the
[MIT License](LICENSE).

Third-party datasets and software remain subject to their
respective licenses.
