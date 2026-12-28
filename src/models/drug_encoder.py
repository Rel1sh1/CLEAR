"""Encode drugs using molecular graphs and patient-conditioned fragment attention."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, "Embedding dimension must be divisible by the number of heads"
        self.dim, self.heads, self.d = dim, heads, dim // heads
        self.q_dense = nn.Linear(dim, dim)
        self.k_dense = nn.Linear(dim, dim)
        self.v_dense = nn.Linear(dim, dim)
        self.o_dense = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x, y):
        B, n = x.shape[0], x.shape[1]
        Q = self.q_dense(x).view(B, n, self.heads, self.d).transpose(1, 2)
        K = self.k_dense(y).view(B, -1, self.heads, self.d).transpose(1, 2)
        V = self.v_dense(y).view(B, -1, self.heads, self.d).transpose(1, 2)
        attn = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(self.d), dim=-1)
        o = (Q + attn @ V).transpose(1, 2).reshape(B, n, self.dim)
        o = self.ln2(self.o_dense(self.ln1(o)))
        return o


class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.net = MultiHeadAttention(dim, heads)

    def forward(self, x):
        return self.net(x, x)


class DrugEncoder(nn.Module):
    def __init__(
        self, n_med, emb_dim, frag_emb, contain_mask, atom_emb, gm_graphs, heads=2, mol_layers=2
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.sub_emb = frag_emb
        self.n_med = n_med
        self.n_frag = frag_emb.num_embeddings
        mask = torch.as_tensor(contain_mask, dtype=torch.bool)
        if tuple(mask.shape) != (n_med, self.n_frag):
            raise ValueError("Inconsistent drug and fragment dimensions")
        self.register_buffer("contains", mask, persistent=False)
        self.sab = SelfAttention(emb_dim, heads)
        self.rela = nn.Linear(emb_dim, self.n_frag)
        self.q_dense = nn.Linear(emb_dim, emb_dim)
        self.k_dense = nn.Linear(emb_dim, emb_dim)

        self.atom_emb = atom_emb
        self.atom_lins = nn.ModuleList([nn.Linear(emb_dim, emb_dim) for _ in range(mol_layers)])
        self._build_atom_blocks(gm_graphs)
        if not self.n_atoms:
            raise ValueError("No atoms in molecular graphs")

    def _build_atom_blocks(self, gm_graphs):
        """Build a block-diagonal transition matrix and atom-to-molecule indices."""
        mol_of_atom, atom_idx, med_of_mol, n_atoms_mol = [], [], [], []
        i0, i1, vals = [], [], []
        offset = 0
        for midx, mols in enumerate(gm_graphs):
            for mol in mols:
                n = int(np.asarray(mol["atom_types"]).size)
                if n == 0:
                    continue
                A = np.asarray(mol["adj"], dtype=np.float64) + np.eye(n)
                A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
                rows = np.arange(n)[:, None].repeat(n, axis=1)
                cols = np.arange(n)[None, :].repeat(n, axis=0)
                i0.append((rows + offset).reshape(-1))
                i1.append((cols + offset).reshape(-1))
                vals.append(A.reshape(-1))
                mol_of_atom += [len(med_of_mol)] * n
                atom_idx += np.asarray(mol["atom_types"]).tolist()
                med_of_mol.append(midx)
                n_atoms_mol.append(n)
                offset += n
        self.n_mols = len(med_of_mol)
        self.n_atoms = offset
        self.register_buffer(
            "atom_idx_all", torch.tensor(atom_idx, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "mol_of_atom", torch.tensor(mol_of_atom, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "med_of_mol", torch.tensor(med_of_mol, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "n_atoms_mol", torch.tensor(n_atoms_mol, dtype=torch.float32), persistent=False
        )
        counts = [0] * self.n_med
        for m in med_of_mol:
            counts[m] += 1
        self.register_buffer(
            "counts_med", torch.tensor(counts, dtype=torch.float32), persistent=False
        )
        if self.n_atoms:
            ind = torch.stack(
                [
                    torch.cat([torch.as_tensor(x) for x in i0]),
                    torch.cat([torch.as_tensor(x) for x in i1]),
                ]
            )
            A_sp = torch.sparse_coo_tensor(
                ind,
                torch.cat([torch.as_tensor(v, dtype=torch.float32) for v in vals]),
                (self.n_atoms, self.n_atoms),
            ).coalesce()
            self.register_buffer("A_sp", A_sp, persistent=False)

    def drug_level(self):
        h = self.atom_emb(self.atom_idx_all)
        for i, lin in enumerate(self.atom_lins):
            h = torch.sparse.mm(self.A_sp, lin(h))
            if i < len(self.atom_lins) - 1:
                h = F.relu(h)
        mol_sum = torch.zeros(self.n_mols, self.emb_dim, device=h.device, dtype=h.dtype)
        mol_sum.index_add_(0, self.mol_of_atom, h)
        mol_vec = mol_sum / self.n_atoms_mol[:, None].clamp_min(1.0)
        med_sum = torch.zeros(self.n_med, self.emb_dim, device=h.device, dtype=h.dtype)
        med_sum.index_add_(0, self.med_of_mol, mol_vec)
        return med_sum / self.counts_med[:, None].clamp_min(1.0)

    def forward_batch(self, queries):
        """Return a drug embedding matrix for each patient query."""
        s = self.sab(self.sub_emb.weight.unsqueeze(0)).squeeze(0)
        w = torch.sigmoid(self.rela(queries))
        main = self.drug_level()
        score = (self.q_dense(main) @ self.k_dense(s).t()) / math.sqrt(self.emb_dim)
        neg = torch.finfo(score.dtype).min
        bias = torch.where(self.contains, torch.zeros_like(score), score.new_full(score.shape, neg))
        empty = ~self.contains.any(dim=-1, keepdim=True)
        bias = torch.where(empty, torch.zeros_like(bias), bias)
        score = score + bias
        attn = torch.softmax(score, dim=-1)
        other = w[:, :, None] * s[None]
        return torch.einsum("mf,bfe->bme", attn, other)
