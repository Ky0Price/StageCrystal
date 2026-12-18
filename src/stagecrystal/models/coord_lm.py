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

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        def split(proj):
            return proj(x).view(len(x), -1, self.n_head, self.d_head).transpose(1, 2)

        q, k, v = map(split, (self.q_proj, self.k_proj, self.v_proj))
        if attn_mask is None and key_padding_mask is None:
            # Undo SDPA's built-in scale so the trained scalar stays differentiable.
            q = q * (self.scale * math.sqrt(self.d_head)).to(q.dtype)
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_drop.p if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                mask = attn_mask[None, None] if attn_mask.dim() == 2 else attn_mask[:, None]
                scores = scores.masked_fill(mask, -torch.inf)
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], -torch.inf)
            prob = scores.float().softmax(-1)
            out = self.attn_drop(prob.to(v.dtype)) @ v
        return self.proj_drop(self.out_proj(out.transpose(1, 2).flatten(2)))


class GPTBlock(nn.Module):
    def __init__(self, d_model, n_head, d_head, d_ff, dropout, use_cross_attn: bool = True):
        super().__init__()
        self.use_cross_attn = use_cross_attn
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SATCausalAttention(d_model, n_head, d_head, dropout=dropout)
        if use_cross_attn:
            self.ln_cross = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.ff[3]._is_residual = True
        self.ln_scale = nn.Parameter(torch.ones(1))

    def forward(self, x, condition=None, mask=None, causal=None, key_padding_mask=None):
        x = x + self.attn(self.ln1(x) * self.ln_scale, causal, key_padding_mask=key_padding_mask)
        if self.use_cross_attn:
            x = x + self.cross_attn(self.ln_cross(x), condition, condition,
                                    key_padding_mask=mask, need_weights=causal is not None)[0]
        return x + self.ff(self.ln2(x))


class SATGPT(nn.Module):
    """Input Z has one entry per atom. prev holds BOS followed by shifted xyz bins."""
    def __init__(self, num_elements, d_model, n_layer, n_head, d_head, d_ff,
                 num_bins, max_length, dropout, init_std,
                 k_dim: int = 0, condition_mode: str = "cross_attn"):
        super().__init__()
        if condition_mode not in ("cross_attn", "prefix"):
            raise ValueError("condition_mode must be 'cross_attn' or 'prefix'")
        if condition_mode == "cross_attn" and d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head for cross-attention")
        self.num_elements = num_elements
        self.d_model, self.n_layer = d_model, n_layer
        self.n_head, self.d_head, self.d_ff = n_head, d_head, d_ff
        self.num_bins, self.max_length = num_bins, max_length
        self.dropout, self.init_std = dropout, init_std
        self.k_dim = k_dim
        self.condition_mode = condition_mode
        # Keep all learned tensors in the original initialization order.
        self.atom_embed = nn.Embedding(num_elements + 2, d_model)
        self.atom_embed_seq = nn.Embedding(num_elements + 2, d_model)
        self.pos_emb = nn.Embedding(max_length, d_model)
        self.gamma_proj = nn.Linear(d_model, d_model)
        self.beta_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.lattice_proj = nn.Linear(6, d_model)
        self.cond_proj = nn.Linear(k_dim, d_model) if k_dim > 0 else None
        self.type_emb = nn.Embedding(4 if condition_mode == "prefix" else 3, d_model)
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
        use_cross = condition_mode == "cross_attn"
        self.layers = nn.ModuleList(
            GPTBlock(d_model, n_head, d_head, d_ff, dropout=dropout, use_cross_attn=use_cross)
            for _ in range(n_layer)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            scale = math.sqrt(2 * self.n_layer) if getattr(module, "_is_residual", False) else 1
            nn.init.normal_(module.weight, std=self.init_std / scale)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def condition(self, z, lattice, cond=None, lead_token=None):
        pad_val = self.num_elements if lead_token is None else lead_token
        seq = F.pad(z.repeat_interleave(3, dim=1), (1, 0), value=pad_val)
        if seq.size(1) > self.max_length:
            raise ValueError("coord.max_length must accommodate 1 + 3 * padded atom count")
        pos = torch.arange(seq.size(1), device=z.device)
        atoms = self.ln_atom(self.atom_embed(seq) + self.pos_emb_atom(pos))
        cell = self.ln_lattice(self.lattice_proj(lattice))[:, None]
        parts = [cell + self.type_emb.weight[0], atoms + self.type_emb.weight[1]]
        masks = [torch.zeros((len(z), 1), dtype=torch.bool, device=z.device), seq.eq(0)]
        if cond is not None and self.cond_proj is not None:
            if cond.dim() == 1:
                cond = cond.unsqueeze(-1)
            ctok = self.ln_cond(self.cond_proj(cond))[:, None] + self.type_emb.weight[2]
            parts.append(ctok)
            masks.append(torch.zeros((len(z), 1), dtype=torch.bool, device=z.device))
        return torch.cat(parts, 1), torch.cat(masks, 1)

    def positions(self, z, offset=0):
        t = torch.arange(offset, offset + 3 * z.size(1), device=z.device)
        return self.pos_emb(t)[None].expand(len(z), -1, -1)

    def forward(self, z, lattice, prev, cond=None, *, reference=True, lengths=None, lead_token=None):
        if prev.dtype != torch.long or prev.shape != (len(z), 3 * z.size(1)):
            raise ValueError("Expected integer [batch, 3 * atoms] previous tokens")
        h = self.coord_embed(prev)
        h[:, :1] = self.bos_embed
        context, mask = self.condition(z, lattice, cond=cond, lead_token=lead_token)
        if self.condition_mode == "prefix":
            c_len = context.size(1)
            t_len = h.size(1)
            if c_len + t_len > self.max_length:
                raise ValueError("coord.max_length must accommodate prefix + 3 * padded atom count")
            coord_tok = h + self.positions(z, offset=c_len) + self.type_emb.weight[3]
            coord_tok = self.drop(self.ln_embed(coord_tok))
            x = torch.cat((context, coord_tok), dim=1)
            total = c_len + t_len
            causal = torch.ones(total, total, dtype=torch.bool, device=z.device).triu(1)
            if lengths is not None:
                coord_pad = torch.arange(t_len, device=z.device)[None] >= lengths[:, None] * 3
            else:
                coord_pad = torch.zeros((len(z), t_len), dtype=torch.bool, device=z.device)
            key_pad = torch.cat((mask, coord_pad), dim=1)
            for layer in self.layers:
                x = layer(x, causal=causal, key_padding_mask=key_pad)
            return self.lm_head(self.ln_f(x))[:, c_len:]

        x = self.drop(self.ln_embed(h + self.positions(z)))
        # Right padding is outside every valid query's causal prefix.
        causal = None
        if reference:
            causal = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=z.device).triu(1)
        for layer in self.layers:
            x = layer(x, context, mask, causal)
        return self.lm_head(self.ln_f(x))

    def forward_sdpa(self, z, lattice, prev, cond=None, lengths=None):
        return self(z, lattice, prev, cond=cond, reference=False, lengths=lengths)

    @torch.no_grad()
    def sample_prefix(self, z, lattice, steps, temperature, top_k, cond=None,
                      lengths=None, lead_token=None):
        if self.training:
            raise ValueError("Call model.eval() before decoding")
        width = 3 * z.size(1)
        ids = z.new_zeros((len(z), width + 1))
        for t in range(steps):
            logits = self(z, lattice, ids[:, :width], cond=cond, reference=True,
                          lengths=lengths, lead_token=lead_token)[:, t]
            ids[:, t + 1] = self.sample_logits(logits.float(), temperature, top_k)
        return ids[:, 1:].float().reshape(len(z), -1, 3) / self.num_bins

    @staticmethod
    def sample_logits(logits, temperature, top_k):
        if temperature == 0:
            return logits.argmax(dim=-1)
        logits = logits / temperature
        if top_k is not None:
            cutoff = logits.topk(top_k).values[:, -1:]
            logits = logits.masked_fill(logits < cutoff, -torch.inf)
        return torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
