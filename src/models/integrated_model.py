"""Predict medications from clinical codes, visit history and retrieved evidence."""

import torch
from torch import nn

from src.models.embedding_layer import CausalEmbeddingEnhancer
from src.models.patient_encoder import PatientEncoder
from src.models.drug_encoder import DrugEncoder


class CLEAR(nn.Module):
    def __init__(self, voc_size, ddi_A, causal, molecules, fragments, projection, device):
        super().__init__()
        self.device = device
        self.emb_dim = emb_dim = 128
        n_diag, n_proc, n_med = voc_size
        self.n_med = n_med
        self.register_buffer("ddi_A", torch.as_tensor(ddi_A, dtype=torch.float32), persistent=False)
        self.emb_diag = nn.Embedding(n_diag, emb_dim)
        self.emb_proc = nn.Embedding(n_proc, emb_dim)
        for emb in (self.emb_diag, self.emb_proc):
            nn.init.uniform_(emb.weight, -0.1, 0.1)
        self.module_a = CausalEmbeddingEnhancer(
            self.emb_diag, self.emb_proc, emb_dim, causal, projection, device
        )
        self.module_b = PatientEncoder(emb_dim, n_med, device)
        atom_emb = nn.Embedding(len(molecules["atom_vocab"]), emb_dim)
        self.frag_emb = nn.Embedding(fragments["H_norm"].shape[1], emb_dim)
        self.linear_out = nn.Linear(3 * emb_dim, n_med)
        self.proj_blocks = nn.ModuleList([self._make_proj_block(emb_dim) for _ in range(3)])
        self.module_c = DrugEncoder(
            n_med, emb_dim, self.frag_emb, fragments["H_norm"] > 0, atom_emb, molecules["gm_graphs"]
        )
        self.med_bias = nn.Parameter(torch.zeros(n_med))
        self.emb_dropout_layer = nn.Dropout(0.4)

    def _make_proj_block(self, dim):
        """Project a feature channel with an identity-initialized linear layer."""
        lin = nn.Linear(dim, dim)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(dim))
            lin.bias.zero_()
        return nn.Sequential(lin, nn.GELU(), nn.LayerNorm(dim))

    def forward(self, samples, pat_ids):
        """Each sample contains past visits, current diagnoses and current procedures."""
        B = len(samples)
        if B == 0:
            raise ValueError("The batch must contain at least one visit")
        visits_d = [
            [(adm[0], adm[4]) for adm in hist] + [(cur_d, -1)] for hist, cur_d, cur_p in samples
        ]
        visits_p = [
            [(adm[1], adm[4]) for adm in hist] + [(cur_p, -1)] for hist, cur_d, cur_p in samples
        ]

        emb_d = self.module_a.enhance_sequence_batch("diag", visits_d)
        emb_p = self.module_a.enhance_sequence_batch("proc", visits_p)
        lengths = [len(v) for v in emb_d]
        Vmax = max(lengths)
        emb_dim = self.emb_dim
        emb_d_pad = torch.zeros(B, Vmax, emb_dim, device=self.device)
        emb_p_pad = torch.zeros(B, Vmax, emb_dim, device=self.device)
        n_med = self.n_med
        hist_meds = []
        for i, (hist, cur_d, cur_p) in enumerate(samples):
            emb_d_pad[i, : lengths[i]] = torch.stack(emb_d[i], dim=1)
            emb_p_pad[i, : lengths[i]] = torch.stack(emb_p[i], dim=1)
            if hist:
                hm = torch.zeros(len(hist), n_med, device=self.device)
                for j, adm in enumerate(hist):
                    hm[j, adm[2]] = 1.0
                hist_meds.append(hm)
            else:
                hist_meds.append(None)

        query, queries = self.module_b.encode_query_batch(
            self.emb_dropout_layer(emb_d_pad), self.emb_dropout_layer(emb_p_pad), lengths
        )
        memory = self.module_c.forward_batch(query)
        patient_repr = self.module_b(query, queries, lengths, hist_meds, memory, pat_ids)
        chunks = patient_repr.chunk(len(self.proj_blocks), dim=-1)
        patient_repr = torch.cat([blk(c) for blk, c in zip(self.proj_blocks, chunks)], dim=-1)

        score = self.linear_out(patient_repr) + self.med_bias

        p = torch.sigmoid(score)
        return score, ((p @ self.ddi_A) * p).sum(dim=-1)
