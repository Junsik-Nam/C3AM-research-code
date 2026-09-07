"""
Conversion utilities from a NetworkX AAG to PyTorch Geometric Data.
"""

import torch
from torch_geometric.data import Data


def networkx_to_pyg(graph):
    """
    Convert a NetworkX adjacency-attributed graph (AAG) to PyTorch Geometric.

    Node features:
        UV features + F-type + F-area + F-loop + F-adj

    Edge features:
        E-type + E-len + E-conv + E-ang + sampled 6D edge features

    Args:
        graph (networkx.Graph): AAG generated from a CAD model.

    Returns:
        torch_geometric.data.Data: PyG graph object.
    """
    node_mapping = {
        node: idx
        for idx, node in enumerate(graph.nodes)
    }

    # --------------------------------------------------------
    # Node features
    # --------------------------------------------------------
    node_features = []
    max_node_feature_len = 0

    for node in graph.nodes:
        features = graph.nodes[node]["features"]

        uv_features = torch.tensor(
            features.get("uv_features", []),
            dtype=torch.float,
        ).flatten()

        f_type = torch.tensor(
            [features.get("F-type", 0)],
            dtype=torch.float,
        )
        f_area = torch.tensor(
            [features.get("F-area", 0.0)],
            dtype=torch.float,
        )
        f_loop = torch.tensor(
            [features.get("F-loop", 0)],
            dtype=torch.float,
        )
        f_adj = torch.tensor(
            [features.get("F-adj", 0)],
            dtype=torch.float,
        )

        feature = torch.cat(
            [uv_features, f_type, f_area, f_loop, f_adj]
        )

        max_node_feature_len = max(
            max_node_feature_len,
            feature.numel(),
        )
        node_features.append(feature)

    if not node_features:
        raise ValueError("The input graph contains no nodes.")

    node_features = [
        torch.cat([
            feature,
            torch.zeros(
                max_node_feature_len - feature.numel(),
                dtype=torch.float,
            ),
        ])
        for feature in node_features
    ]

    node_features = torch.stack(node_features)

    # --------------------------------------------------------
    # Edge index and edge features
    # --------------------------------------------------------
    edge_index = []
    edge_features = []
    max_edge_feature_len = 0

    for u, v, data in graph.edges(data=True):
        edge_index.append([
            node_mapping[u],
            node_mapping[v],
        ])

        properties = data.get("properties", {})

        e_type = torch.tensor(
            [properties.get("E-type", 0)],
            dtype=torch.float,
        )
        e_len = torch.tensor(
            [properties.get("E-len", 0.0)],
            dtype=torch.float,
        )
        e_conv = torch.tensor(
            [properties.get("E-conv", 0)],
            dtype=torch.float,
        )
        e_ang = torch.tensor(
            [properties.get("E-ang", 0.0)],
            dtype=torch.float,
        )

        e_6d_features = torch.tensor(
            data.get("features", []),
            dtype=torch.float,
        ).flatten()

        edge_feature = torch.cat([
            e_type,
            e_len,
            e_conv,
            e_ang,
            e_6d_features,
        ])

        max_edge_feature_len = max(
            max_edge_feature_len,
            edge_feature.numel(),
        )
        edge_features.append(edge_feature)

    if edge_features:
        edge_features = [
            torch.cat([
                feature,
                torch.zeros(
                    max_edge_feature_len - feature.numel(),
                    dtype=torch.float,
                ),
            ])
            for feature in edge_features
        ]

        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long,
        ).t().contiguous()

        edge_features = torch.stack(edge_features)

    else:
        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long,
        )
        edge_features = torch.empty(
            (0, 0),
            dtype=torch.float,
        )

    return Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_features,
    )
