"""Encode molecular effects and weight clinical codes by their roles in a directed graph."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class MolecularEffectGraph(nn.Module):
    def __init__(self, in_channels, out_channels, device, levels=5):
        super().__init__()
        self.device = device
        self.levels = levels + 1
        self.conv1 = RGCNConv(in_channels, out_channels, self.levels)
        self.conv2 = RGCNConv(out_channels, out_channels, self.levels)

    def build_edge_index_and_type(self, entity_mole_weight):
        """Assign relation types by binning molecular effect scores."""
        w = entity_mole_weight
        k, n = w.shape
        src_list, dst_list, type_list = [], [], []
        for level in range(1, self.levels):
            lo, hi = level / self.levels, (level + 1) / self.levels
            rows, cols = torch.nonzero((w > lo) & (w <= hi), as_tuple=True)
            if rows.numel():
                src_list.append(cols + k)
                dst_list.append(rows)
                type_list.append(rows.new_full((rows.numel(),), level, dtype=torch.long))
        if not src_list:
            src_list.append(torch.zeros(k, dtype=torch.long, device=w.device))
            dst_list.append(torch.arange(k, device=w.device))
            type_list.append(torch.zeros(k, dtype=torch.long, device=w.device))
        edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)])
        edge_type = torch.cat(type_list)
        return edge_index.long().to(self.device), edge_type.long().to(self.device)

    def forward_cached(self, emb_entity, emb_mole, edge_index, edge_type):
        x_entity = emb_entity.squeeze(0)
        x_mole = emb_mole.squeeze(0)
        x = torch.cat([x_entity, x_mole], dim=0)
        out = F.relu(self.conv1(x, edge_index, edge_type))
        out = self.conv2(out, edge_index, edge_type)
        return out[: x_entity.size(0)].unsqueeze(0)


class LearnableMaskLayer(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.mask_weights = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        return x * self.mask_weights


class CausalWeight(nn.Module):
    """Apply a learned mask to each node group."""

    def __init__(self, emb_dim):
        super().__init__()
        self.list_weights = nn.ModuleList([LearnableMaskLayer(emb_dim) for _ in range(4)])

    def forward(self, x, echelon_tensors):
        out = torch.zeros_like(x)
        for e, idx in enumerate(echelon_tensors):
            if idx.numel():
                out[:, idx, :] = self.list_weights[e](x[:, idx, :])
        return out

    def node_classify(self, graph):
        """Group nodes into sources, isolated nodes, intermediates and sinks."""
        echelon = [[], [], [], []]
        for node in graph.nodes():
            indeg = graph.in_degree(node)
            outdeg = graph.out_degree(node)
            if indeg == 0 and outdeg == 0:
                echelon[1].append(node)
            elif indeg > 0 and outdeg == 0:
                echelon[3].append(node)
            elif indeg == 0 and outdeg > 0:
                echelon[0].append(node)
            else:
                echelon[2].append(node)
        return echelon
