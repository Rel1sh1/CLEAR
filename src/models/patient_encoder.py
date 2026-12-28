"""Encode visit sequences and retrieve similar visits from other training patients."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class PatientEncoder(nn.Module):
    def __init__(self, emb_dim, n_med, device, pat_sim_topk=16):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_med = n_med
        self.device = device
        self.pat_sim_topk = pat_sim_topk
        self.pat_logtau = nn.Parameter(torch.zeros(()))
        self.pat_keys = self.pat_vals = self.pat_owner = None
        self._pat_buffer = []
        self._last_query = None
        self.gru_d = nn.GRU(emb_dim, emb_dim * 2, batch_first=True)
        self.gru_p = nn.GRU(emb_dim, emb_dim * 2, batch_first=True)
        self.query_layer = nn.Sequential(nn.ReLU(), nn.Linear(emb_dim * 4, emb_dim))

    def record_pat_sim(self, target_meds, pat_ids):
        """Collect detached training visits for the next epoch."""
        q = self._last_query
        if q.size(0) != len(target_meds):
            raise ValueError(
                "Query batch size (%d) differs from target count (%d)"
                % (q.size(0), len(target_meds))
            )
        vals = torch.zeros(q.size(0), self.n_med, dtype=torch.float32)
        for i, tgt in enumerate(target_meds):
            if tgt is not None and len(tgt) > 0:
                vals[i, torch.as_tensor(list(tgt), dtype=torch.long)] = 1.0
        if pat_ids is None:
            raise ValueError("Patient IDs are required to exclude same-patient visits")
        owner = torch.as_tensor(list(pat_ids), dtype=torch.long)
        self._pat_buffer.append((F.normalize(q.float().cpu(), dim=-1), vals, owner))

    def rebuild_pat_sim_table(self):
        keys, vals, owners = zip(*self._pat_buffer)
        self.pat_keys = torch.cat(keys).to(self.device)
        self.pat_vals = torch.cat(vals).to(self.device)
        self.pat_owner = torch.cat(owners).to(self.device)
        self._pat_buffer.clear()

    def retrieve(self, query, mem_b, pat_ids):
        """Combine prescriptions from the nearest eligible training visits."""
        B = query.size(0)
        if self.pat_keys is None or self.pat_keys.size(0) == 0:
            return torch.zeros(B, self.emb_dim, device=query.device, dtype=query.dtype)
        k = min(self.pat_sim_topk, self.pat_keys.size(0))
        sim = torch.matmul(F.normalize(query, dim=-1), self.pat_keys.t())
        ok = None
        if pat_ids is not None and self.pat_owner is not None:
            ids = torch.as_tensor(pat_ids, device=self.pat_owner.device).reshape(-1)
            ok = self.pat_owner.unsqueeze(0) != ids.unsqueeze(1)
            sim = sim.masked_fill(~ok, -1e4)
        topv, topi = sim.topk(k, dim=-1)
        s = topv
        s = (s - s.mean(dim=-1, keepdim=True)) / (
            s.std(dim=-1, keepdim=True, unbiased=k > 1) + 1e-6
        )
        w = F.softmax(s / torch.exp(self.pat_logtau), dim=-1)
        w = torch.nan_to_num(w, nan=0.0)
        if ok is not None:
            w = w * ok.gather(1, topi).to(w.dtype)
        vals = self.pat_vals[topi]
        drug_mix = (w.unsqueeze(-1) * vals).sum(dim=1)
        return torch.bmm(drug_mix.unsqueeze(1), mem_b).squeeze(1)

    def encode_query_batch(self, emb_diag_batch, emb_proc_batch, lengths):
        """Encode padded visit sequences and recover the original batch order."""
        B, Vmax, _ = emb_diag_batch.shape
        lengths = list(lengths)
        order = sorted(range(B), key=lambda i: lengths[i], reverse=True)
        inv = [0] * B
        for r, i in enumerate(order):
            inv[i] = r
        len_sorted = [lengths[i] for i in order]
        o1, _ = self.gru_d(
            pack_padded_sequence(
                emb_diag_batch[order], len_sorted, batch_first=True, enforce_sorted=True
            )
        )
        o2, _ = self.gru_p(
            pack_padded_sequence(
                emb_proc_batch[order], len_sorted, batch_first=True, enforce_sorted=True
            )
        )
        o1, _ = pad_packed_sequence(o1, batch_first=True, total_length=Vmax)
        o2, _ = pad_packed_sequence(o2, batch_first=True, total_length=Vmax)
        o1 = o1[inv]
        o2 = o2[inv]
        queries = self.query_layer(torch.cat([o1, o2], dim=-1))
        q_idx = torch.tensor([max(l - 1, 0) for l in lengths], device=self.device)
        query = queries[torch.arange(B, device=self.device), q_idx]
        return query, queries

    def forward(self, query, queries, lengths, history_meds, memory, pat_ids):
        self._last_query = query.detach()
        neighbors = self.retrieve(query, memory, pat_ids)
        q = query.unsqueeze(1)
        history = torch.zeros_like(q)
        for i, meds in enumerate(history_meds):
            if meds is None:
                continue
            keys = queries[i : i + 1, : lengths[i] - 1]
            weights = F.softmax(q[i : i + 1] @ keys.transpose(-2, -1), dim=-1)
            history[i : i + 1] = (weights @ meds.unsqueeze(0)) @ memory[i]
        return torch.cat([query, history.squeeze(1), neighbors], dim=-1)
