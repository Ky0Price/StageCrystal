"""SATGPT with integer teacher forcing and causal scaled dot-product attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class AtomTokenEmbed(nn.Module):
    def __init__(self, num_types, emb_dim):
        super().__init__()
        self.emb = nn.Embedding(num_types, emb_dim)

    def forward(self, zs):
        return self.emb(zs)


class SATCausalAttention(nn.Module):
    def __init__(self, d_model, n_head, d_head, dropout):
        super().__init__()
        self.n_head, self.d_head = n_head, d_head
        self.scale = nn.Parameter(torch.tensor(1 / math.sqrt(d_head)))
        self.q_proj = nn.Linear(d_model, n_head * d_head)
        self.k_proj = nn.Linear(d_model, n_head * d_head)
        self.v_proj = nn.Linear(d_model, n_head * d_head)
        self.out_proj = nn.Linear(n_head * d_head, d_model)
        self.out_proj._is_residual = True
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.struct_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x, attn_mask=None):
        def split(proj):
            return proj(x).view(len(x), -1, self.n_head, self.d_head).transpose(1, 2)

        q, k, v = map(split, (self.q_proj, self.k_proj, self.v_proj))
        if attn_mask is None:
            # Undo SDPA's built-in scale so the trained scalar stays differentiable.
            q = q * (self.scale * math.sqrt(self.d_head)).to(q.dtype)
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            prob = scores.float().masked_fill(attn_mask, -torch.inf).softmax(-1)
            out = self.attn_drop(prob.to(v.dtype)) @ v
        return self.proj_drop(self.out_proj(out.transpose(1, 2).flatten(2)))


class GPTBlock(nn.Module):
    def __init__(self, d_model, n_head, d_head, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SATCausalAttention(d_model, n_head, d_head, dropout=dropout)
        self.ln_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.ff[3]._is_residual = True
        self.ln_scale = nn.Parameter(torch.ones(1))

    def forward(self, x, condition, mask, causal=None):
        x = x + self.attn(self.ln1(x) * self.ln_scale, causal)
        x = x + self.cross_attn(self.ln_cross(x), condition, condition,
                                key_padding_mask=mask, need_weights=causal is not None)[0]
        return x + self.ff(self.ln2(x))


class SATGPT(nn.Module):
    """Input Z has one entry per atom. prev holds BOS followed by shifted xyz bins."""
    def __init__(self, num_elements, d_model, n_layer, n_head, d_head, d_ff,
                 num_bins, max_length, dropout, init_std):
        super().__init__()
        if n_head * d_head != d_model:
            raise ValueError("Expected n_head * d_head == d_model")
        self.num_elements = num_elements
        self.d_model, self.n_layer = d_model, n_layer
        self.n_head, self.d_head, self.d_ff = n_head, d_head, d_ff
        self.num_bins, self.max_length = num_bins, max_length
        self.dropout, self.init_std = dropout, init_std
        # Keep all learned tensors in the original initialization order.
        self.atom_embed = nn.Embedding(num_elements + 2, d_model)
        self.atom_embed_seq = nn.Embedding(num_elements + 2, d_model)
        self.pos_emb = nn.Embedding(max_length, d_model)
        self.gamma_proj = nn.Linear(d_model, d_model)
        self.beta_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.lattice_proj = nn.Linear(6, d_model)
        self.type_emb = nn.Embedding(3, d_model)
        self.coord_embed = nn.Embedding(num_bins, d_model)
        self.bos_embed = nn.Parameter(torch.randn(1, 1, d_model))
        self.lm_head = nn.Linear(d_model, num_bins)
        self.pos_emb_atom = nn.Embedding(max_length, d_model)
        self.index_emb_atom = nn.Embedding(max_length, d_model)
        self.axis_emb_condition = nn.Embedding(4, d_model)
        self.atom_group_emb = nn.Parameter(torch.randn(1, 1, d_model) * init_std)
        self.ln_pos = nn.LayerNorm(d_model)
        self.ln_atom = nn.LayerNorm(d_model)
        self.ln_lattice = nn.LayerNorm(d_model)
        self.ln_cond = nn.LayerNorm(d_model)
        self.ln_embed = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            GPTBlock(d_model, n_head, d_head, d_ff, dropout=dropout) for _ in range(n_layer)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            scale = math.sqrt(2 * self.n_layer) if getattr(module, "_is_residual", False) else 1
            nn.init.normal_(module.weight, std=self.init_std / scale)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def condition(self, z, lattice):
        seq = F.pad(z.repeat_interleave(3, dim=1), (1, 0), value=self.num_elements)
        if seq.size(1) > self.max_length:
            raise ValueError("coord.max_length must accommodate 1 + 3 * padded atom count")
        pos = torch.arange(seq.size(1), device=z.device)
        atoms = self.ln_atom(self.atom_embed(seq) + self.pos_emb_atom(pos))
        cell = self.ln_lattice(self.lattice_proj(lattice))[:, None]
        context = torch.cat((cell + self.type_emb.weight[0], atoms + self.type_emb.weight[1]), 1)
        return context, F.pad(seq.eq(0), (1, 0))

    def positions(self, z):
        t = torch.arange(3 * z.size(1), device=z.device)
        return self.pos_emb(t)[None].expand(len(z), -1, -1)

    def forward(self, z, lattice, prev, *, reference=True):
        if prev.dtype != torch.long or prev.shape != (len(z), 3 * z.size(1)):
            raise ValueError("Expected integer [batch, 3 * atoms] previous tokens")
        h = self.coord_embed(prev)
        h[:, :1] = self.bos_embed
        x = self.drop(self.ln_embed(h + self.positions(z)))
        context, mask = self.condition(z, lattice)
        # Right padding is outside every valid query's causal prefix.
        causal = None
        if reference:
            causal = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=z.device).triu(1)
        for layer in self.layers:
            x = layer(x, context, mask, causal)
        return self.lm_head(self.ln_f(x))

    def forward_sdpa(self, z, lattice, prev):
        return self(z, lattice, prev, reference=False)

    @staticmethod
    def sample_logits(logits, temperature, top_k):
        if temperature == 0:
            return logits.argmax(dim=-1)
        logits = logits / temperature
        if top_k is not None:
            cutoff = logits.topk(top_k).values[:, -1:]
            logits = logits.masked_fill(logits < cutoff, -torch.inf)
        return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
