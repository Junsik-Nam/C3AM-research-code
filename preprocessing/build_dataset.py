"""
Build PyTorch Geometric graph datasets from MFCAD++ STEP files.

Example:
    python build_dataset.py ^
        --step_dir ./data/step/train ^
        --label_dir ./data/label/train ^
        --output ./data/processed/train_data.pt
"""

import argparse
import json
import os
import time
from datetime import datetime

import networkx as nx
import torch
from tqdm import tqdm

from OCC.Extend.DataExchange import read_step_file
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from feature_extraction import (
    extract_edge_6d,
    extract_edge_properties,
    extract_face_features,
    extract_uv_features,
)
from graph_conversion import networkx_to_pyg


def load_labels_from_json(json_path):
    """
    Load face labels from a JSON file.

    The public repository version supports either:
      1) a JSON list, e.g. [0, 0, 3, 3, 7]
      2) a JSON object containing a "labels" list.

    If your released MFCAD++ label files use another schema, adapt only this
    function and document the schema in the repository README.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"Label file not found: {json_path}"
        )

    with open(json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        labels = payload

    elif isinstance(payload, dict) and "labels" in payload:
        labels = payload["labels"]

    else:
        raise ValueError(
            "Unsupported label JSON schema. "
            "Expected a list or a dictionary with key 'labels'."
        )

    return torch.tensor(
        labels,
        dtype=torch.long,
    )


def build_aag(shape):
    """
    Build an adjacency-attributed graph (AAG) from an OpenCascade shape.

    Nodes represent B-rep faces.
    Edges represent shared B-rep edges between adjacent faces.
    """
    graph = nx.Graph()
    face_index = {}

    # Map each topological edge to its adjacent faces once.
    edge_to_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(
        shape,
        TopAbs_EDGE,
        TopAbs_FACE,
        edge_to_faces,
    )

    # --------------------------------------------------------
    # Add face nodes
    # --------------------------------------------------------
    face_explorer = TopExp_Explorer(
        shape,
        TopAbs_FACE,
    )

    index = 0

    while face_explorer.More():
        face = face_explorer.Current()

        uv_features = extract_uv_features(face)
        face_features = extract_face_features(
            face,
            uv_features,
        )

        edge_explorer = TopExp_Explorer(
            face,
            TopAbs_EDGE,
        )

        adjacent_face_count = 0

        while edge_explorer.More():
            edge = edge_explorer.Current()

            if edge_to_faces.Contains(edge):
                connected_faces = edge_to_faces.FindFromKey(
                    edge
                )
                adjacent_face_count += max(
                    connected_faces.Size() - 1,
                    0,
                )

            edge_explorer.Next()

        face_features["F-adj"] = adjacent_face_count

        face_index[face] = index
        graph.add_node(
            index,
            features=face_features,
        )

        index += 1
        face_explorer.Next()

    # --------------------------------------------------------
    # Add adjacency edges
    # --------------------------------------------------------
    edge_explorer = TopExp_Explorer(
        shape,
        TopAbs_EDGE,
    )

    while edge_explorer.More():
        edge = edge_explorer.Current()

        if not edge_to_faces.Contains(edge):
            edge_explorer.Next()
            continue

        connected_faces = edge_to_faces.FindFromKey(
            edge
        )

        if connected_faces.Size() == 2:
            face1 = connected_faces.First()
            face2 = connected_faces.Last()

            edge_6d_features = extract_edge_6d(
                edge,
                num_samples=10,
            )

            edge_properties = extract_edge_properties(
                edge,
                connected_faces,
            )

            graph.add_edge(
                face_index[face1],
                face_index[face2],
                features=edge_6d_features,
                properties=edge_properties,
            )

        edge_explorer.Next()

    return graph


def process_dataset(
    step_dir,
    label_dir,
    output_path,
    log_path,
):
    """
    Convert all STEP files in a dataset split to PyTorch Geometric objects.
    """
    step_files = sorted([
        os.path.join(step_dir, filename)
        for filename in os.listdir(step_dir)
        if filename.lower().endswith(
            (".stp", ".step")
        )
    ])

    print("=" * 70)
    print("MFCAD++ dataset preprocessing")
    print("=" * 70)
    print(f"STEP files found: {len(step_files):,}")
    print(f"Output file: {output_path}")
    print(f"Log file: {log_path}")
    print("=" * 70)

    data_list = []
    success_count = 0
    failed_count = 0
    failed_files = []
    processing_times = []

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as log_file:
        log_file.write("=" * 70 + "\n")
        log_file.write(
            "MFCAD++ preprocessing log\n"
        )
        log_file.write(
            "Start time: "
            f"{datetime.now():%Y-%m-%d %H:%M:%S}\n"
        )
        log_file.write("=" * 70 + "\n\n")

    start_time = time.time()

    for index, step_file in enumerate(
        tqdm(
            step_files,
            desc="Processing",
            unit="file",
            ncols=100,
        )
    ):
        file_start_time = time.time()
        filename = os.path.basename(step_file)

        try:
            shape = read_step_file(step_file)
            aag = build_aag(shape)
            pyg_data = networkx_to_pyg(aag)

            label_filename = (
                os.path.splitext(filename)[0]
                + ".json"
            )
            label_path = os.path.join(
                label_dir,
                label_filename,
            )

            labels = load_labels_from_json(
                label_path
            )

            if labels.numel() != pyg_data.x.size(0):
                raise ValueError(
                    "The number of face labels does not "
                    "match the number of graph nodes: "
                    f"{labels.numel()} labels vs "
                    f"{pyg_data.x.size(0)} nodes."
                )

            pyg_data.y = labels
            pyg_data.source_file = filename
            data_list.append(pyg_data)

            elapsed = (
                time.time()
                - file_start_time
            )
            processing_times.append(elapsed)
            success_count += 1

            with open(
                log_path,
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(
                    f"[OK] "
                    f"[{index + 1:5d}/"
                    f"{len(step_files)}] "
                    f"{filename:50s} | "
                    f"Nodes: "
                    f"{aag.number_of_nodes():4d} | "
                    f"Edges: "
                    f"{aag.number_of_edges():4d} | "
                    f"Time: {elapsed:.2f}s\n"
                )

        except Exception as exc:
            failed_count += 1
            failed_files.append(filename)

            with open(
                log_path,
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(
                    f"[FAILED] "
                    f"[{index + 1:5d}/"
                    f"{len(step_files)}] "
                    f"{filename:50s} | "
                    f"{type(exc).__name__}: "
                    f"{str(exc)[:200]}\n"
                )

    os.makedirs(
        os.path.dirname(output_path)
        or ".",
        exist_ok=True,
    )

    torch.save(
        data_list,
        output_path,
    )

    total_elapsed = (
        time.time()
        - start_time
    )

    print("\n" + "=" * 70)
    print("Preprocessing completed")
    print("=" * 70)
    print(f"Total files: {len(step_files):,}")
    print(f"Successful: {success_count:,}")
    print(f"Failed: {failed_count:,}")
    print(
        f"Elapsed time: "
        f"{total_elapsed / 3600:.2f} h"
    )
    print(
        f"Saved graphs: {len(data_list):,}"
    )
    print(
        f"Dataset saved to: {output_path}"
    )

    if data_list:
        total_nodes = sum(
            graph.x.size(0)
            for graph in data_list
        )
        total_edges = sum(
            graph.edge_index.size(1)
            for graph in data_list
        )

        print(
            f"Total nodes: "
            f"{total_nodes:,}"
        )
        print(
            f"Total graph edges: "
            f"{total_edges:,}"
        )
        print(
            f"Average nodes/graph: "
            f"{total_nodes / len(data_list):.1f}"
        )
        print(
            f"Average edges/graph: "
            f"{total_edges / len(data_list):.1f}"
        )

    with open(
        log_path,
        "a",
        encoding="utf-8",
    ) as log_file:
        log_file.write("\n" + "=" * 70 + "\n")
        log_file.write("Final summary\n")
        log_file.write("=" * 70 + "\n")
        log_file.write(
            f"Total files: "
            f"{len(step_files):,}\n"
        )
        log_file.write(
            f"Successful: "
            f"{success_count:,}\n"
        )
        log_file.write(
            f"Failed: "
            f"{failed_count:,}\n"
        )
        log_file.write(
            f"Elapsed time: "
            f"{total_elapsed:.2f}s\n"
        )
        log_file.write(
            "End time: "
            f"{datetime.now():%Y-%m-%d %H:%M:%S}\n"
        )

        if failed_files:
            log_file.write(
                "\nFailed files:\n"
            )
            for filename in failed_files:
                log_file.write(
                    f"  - {filename}\n"
                )

    return data_list


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert MFCAD++ STEP files "
            "to PyTorch Geometric graph data."
        )
    )

    parser.add_argument(
        "--step_dir",
        required=True,
        help="Directory containing STEP files.",
    )

    parser.add_argument(
        "--label_dir",
        required=True,
        help="Directory containing face-label JSON files.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output .pt file.",
    )

    parser.add_argument(
        "--log",
        default="processing_summary.log",
        help="Preprocessing log file.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    process_dataset(
        step_dir=args.step_dir,
        label_dir=args.label_dir,
        output_path=args.output,
        log_path=args.log,
    )
