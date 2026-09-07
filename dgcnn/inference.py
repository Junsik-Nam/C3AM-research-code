"""
Run face-level inference with the four-layer C3AM DGCNN.

A checkpoint can be produced by running train.py.

Example:
    python inference.py \
        --graph ../data/sample_graph.pt \
        --checkpoint ../outputs/dgcnn_4layer_best.pth \
        --class_mapping ../data/class_mapping.json
"""

import argparse
import json

import torch
from torch_geometric.loader import DataLoader

from model import DGCNNBaseline


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph",
        required=True,
        help="Path to a PyTorch Geometric graph file.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a checkpoint produced by train.py.",
    )
    parser.add_argument(
        "--class_mapping",
        default="../data/class_mapping.json",
        help="Path to class_mapping.json.",
    )
    parser.add_argument(
        "--input_dim",
        type=int,
        default=179,
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=384,
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=25,
    )
    parser.add_argument("--k1", type=int, default=12)
    parser.add_argument("--k2", type=int, default=24)
    parser.add_argument("--k3", type=int, default=36)
    parser.add_argument("--k4", type=int, default=48)

    return parser.parse_args()


def load_class_mapping(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@torch.no_grad()
def main():
    args = parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    graph = torch.load(
        args.graph,
        map_location="cpu",
        weights_only=False,
    )

    dataset = graph if isinstance(graph, list) else [graph]

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
    )

    model = DGCNNBaseline(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.num_classes,
        k1=args.k1,
        k2=args.k2,
        k3=args.k3,
        k4=args.k4,
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    class_mapping = load_class_mapping(
        args.class_mapping
    )

    for graph_index, batch in enumerate(loader):
        batch = batch.to(device)

        logits = model(
            batch.x,
            batch.batch,
        )
        predictions = logits.argmax(dim=1)

        print(f"Graph {graph_index}")

        for face_index, class_id in enumerate(
            predictions.cpu().tolist()
        ):
            class_name = class_mapping.get(
                str(class_id),
                f"Class_{class_id}",
            )
            print(
                f"  Face {face_index}: "
                f"{class_id} ({class_name})"
            )


if __name__ == "__main__":
    main()
