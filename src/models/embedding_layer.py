"""Aggregate graph-enhanced diagnosis and procedure embeddings for each visit."""
import networkx as nx
import torch
import torch.nn as nn

from src.models.hetero_homo import CausalWeight, MolecularEffectGraph


class CausalEmbeddingEnhancer(nn.Module):
    def __init__(self, emb_diag, emb_proc, emb_dim, causal_artifacts, binary_projection, device):
        super().__init__()
        self.emb_diag = emb_diag
        self.emb_proc = emb_proc
        self.causal = causal_artifacts
        self.device = device
        self.emb_dim = emb_dim
        n_mole = binary_projection.shape[1]
        self.emb_mole = nn.Embedding(n_mole, emb_dim)
        bp = torch.as_tensor(binary_projection, device=device)
        rel = {k: getattr(causal_artifacts, k).to(device) @ bp for k in ("diag", "proc")}
        self.register_buffer("rel_d", rel["diag"].float(), persistent=False)
        self.register_buffer("rel_p", rel["proc"].float(), persistent=False)
        self.register_buffer("mole_idx", torch.arange(n_mole, device=device), persistent=False)

        self.hetero_d = MolecularEffectGraph(emb_dim, emb_dim, device)
        self.hetero_p = MolecularEffectGraph(emb_dim, emb_dim, device)
        self.homo_d = CausalWeight(emb_dim)
        self.homo_p = CausalWeight(emb_dim)

        self._static = {}

    def _static_for(self, gtype, codes, adm_id):
        in_vg = adm_id >= 0 and int(adm_id) in self.causal.visit_graphs
        key = (gtype, tuple(codes), in_vg)
        st = self._static.get(key)
        if st is None:
            st = self._build_static(gtype, codes, adm_id, in_vg)
            self._static[key] = st
        return st

    def _build_static(self, gtype, codes, adm_id, in_vg):
        st = {"codes": torch.tensor(codes, dtype=torch.long, device=self.device)}
        if in_vg:
            graph = self.causal.visit_graphs[int(adm_id)][gtype].copy()
        else:
            graph = self.causal.agg[gtype].subgraph(codes).copy()
        graph.add_nodes_from(codes)
        graph = nx.relabel_nodes(graph, {c: i for i, c in enumerate(codes)})
        homo = self.homo_d if gtype == "diag" else self.homo_p
        st["echelons"] = [
            torch.tensor(e, dtype=torch.long, device=self.device) for e in homo.node_classify(graph)
        ]
        rel = self.rel_d if gtype == "diag" else self.rel_p
        hetero = self.hetero_d if gtype == "diag" else self.hetero_p
        st["edge_index"], st["edge_type"] = hetero.build_edge_index_and_type(rel[codes])
        return st

    def enhance_sequence_batch(self, gtype, patients_visits):
        """Batch disjoint visit graphs and pool the resulting embeddings by visit."""
        n_patients = len(patients_visits)
        if n_patients == 0:
            return []
        emb_table = self.emb_diag if gtype == "diag" else self.emb_proc
        homo = self.homo_d if gtype == "diag" else self.homo_p
        hetero = self.hetero_d if gtype == "diag" else self.hetero_p

        stats, xs, visit_of = [], [], []
        for pi, visits in enumerate(patients_visits):
            for codes, adm_id in visits:
                visit_of.append(pi)
                if not codes:
                    stats.append(None)
                    continue
                st = self._static_for(gtype, codes, adm_id)
                stats.append(st)
                xs.append(emb_table(st["codes"]))

        n_mole = self.emb_mole.num_embeddings
        emb_mole = self.emb_mole(self.mole_idx)
        merged_parts, edge_list = [], []
        ent_sizes, offsets = [], []
        offset, it = 0, 0
        for st in stats:
            if st is None:
                offsets.append(offset)
                ent_sizes.append(0)
                continue
            xv = xs[it]
            it += 1
            k = st["codes"].numel()
            merged_parts.append(torch.cat([xv, emb_mole], dim=0))
            ei = st["edge_index"].clone()
            ei[0] += offset
            ei[1] += offset
            edge_list.append(ei)
            offsets.append(offset)
            ent_sizes.append(k)
            offset += k + n_mole
        if merged_parts:
            x_all = torch.cat(merged_parts, dim=0).unsqueeze(0)
            merged_ei = torch.cat(edge_list, dim=1)
            merged_et = torch.cat([st["edge_type"] for st in stats if st is not None])
            out_all = hetero.forward_cached(
                x_all, torch.zeros(1, 0, self.emb_dim, device=self.device), merged_ei, merged_et
            ).squeeze(0)
            outs = [
                out_all[offsets[i] : offsets[i] + ent_sizes[i]] if ent_sizes[i] else None
                for i in range(len(stats))
            ]
        else:
            outs = [None] * len(stats)

        results = [[] for _ in range(n_patients)]
        for i, st in enumerate(stats):
            if st is None:
                vec = torch.zeros(1, self.emb_dim, device=self.device)
            else:
                x = outs[i].unsqueeze(0)
                x = homo(x, st["echelons"])
                vec = x.sum(dim=1)
            results[visit_of[i]].append(vec)
        return results
