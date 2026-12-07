"""Dynamic graph attention classifier (GATv2) with global mean pooling over taxon nodes."""
from __future__ import annotations
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, global_mean_pool


class TaxonGATv2(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        hidden: int = 16,
        heads: int = 2,
        num_nodes: int | None = None,
        node_emb_dim: int = 0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_emb_dim = int(node_emb_dim)
        eff_in = in_channels + (self.node_emb_dim if self.node_emb_dim > 0 else 0)
        if self.node_emb_dim > 0:
            if num_nodes is None or num_nodes <= 0:
                raise ValueError("num_nodes must be positive when node_emb_dim > 0")
            self.node_emb = nn.Embedding(num_nodes, self.node_emb_dim)
        else:
            self.node_emb = None
        self.conv1 = GATv2Conv(eff_in, hidden, heads=heads, dropout=0.1)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=1, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 1))

    def forward(self, x, edge_index, batch):
        if self.node_emb is not None:
            n_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
            node_ids = torch.arange(self.num_nodes, device=x.device).repeat(n_graphs)
            x = torch.cat([x, self.node_emb(node_ids)], dim=-1)
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        return self.head(global_mean_pool(x, batch)).view(-1)


NoPriorGAT = TaxonGATv2
