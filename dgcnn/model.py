"""
DGCNN model definition used in the C3AM machining-feature recognition experiments.
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import DynamicEdgeConv


class EdgeBlock(torch.nn.Module):
    """Residual MLP used inside DynamicEdgeConv."""

    def __init__(self, in_channels, out_channels, dropout=0.15):
        super().__init__()

        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_channels, out_channels),
            torch.nn.BatchNorm1d(out_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=dropout),
            torch.nn.Linear(out_channels, out_channels),
            torch.nn.BatchNorm1d(out_channels),
            torch.nn.ReLU(),
        )

        self.projection = (
            torch.nn.Linear(in_channels, out_channels)
            if in_channels != out_channels
            else torch.nn.Identity()
        )

    def forward(self, x):
        return self.net(x) + self.projection(x)


class DGCNNBaseline(torch.nn.Module):
    """
    Four-layer baseline DGCNN without attention or multi-scale fusion.

    The final DynamicEdgeConv output is passed to a classification MLP.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        k1=12,
        k2=24,
        k3=36,
        k4=48,
    ):
        super().__init__()

        self.conv1 = DynamicEdgeConv(
            nn=EdgeBlock(2 * input_dim, hidden_dim, dropout=0.15),
            k=k1,
        )
        self.conv2 = DynamicEdgeConv(
            nn=EdgeBlock(2 * hidden_dim, hidden_dim, dropout=0.15),
            k=k2,
        )
        self.conv3 = DynamicEdgeConv(
            nn=EdgeBlock(2 * hidden_dim, hidden_dim, dropout=0.15),
            k=k3,
        )
        self.conv4 = DynamicEdgeConv(
            nn=EdgeBlock(2 * hidden_dim, hidden_dim, dropout=0.15),
            k=k4,
        )

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 512),
            torch.nn.BatchNorm1d(512),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(512, 256),
            torch.nn.BatchNorm1d(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=0.25),
            torch.nn.Linear(256, output_dim),
        )

    def forward(self, x, batch):
        x1 = F.relu(self.conv1(x, batch))
        x2 = F.relu(self.conv2(x1, batch))
        x3 = F.relu(self.conv3(x2, batch))
        x4 = F.relu(self.conv4(x3, batch))
        return self.mlp(x4)
