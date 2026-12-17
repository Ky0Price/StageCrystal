"""Pre-norm lattice regressor with element-sequence FiLM conditioning."""
import torch
from torch import nn
from torch.nn import functional as F


class FiLMLayerNorm(nn.LayerNorm):
    def forward(self, x, modulation=None):
        x = super().forward(x)
        if modulation is None:
            return x
        gamma, beta = modulation.chunk(2, dim=-1)
        return gamma[:, None] * x + beta[:, None]


class TransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, d_cond,
                 film_hidden, use_film: bool = True):
        super().__init__(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        # The reference replaces attention with a zero-attention-dropout module.
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = FiLMLayerNorm(d_model)
        self.norm2 = FiLMLayerNorm(d_model)
        self.d_cond = d_cond
        self.use_film = use_film
        if use_film:
            def projection():
                return nn.Sequential(nn.Linear(d_cond, film_hidden), nn.ReLU(),
                                     nn.Linear(film_hidden, 2 * d_model))
            self.film1 = projection()
            self.film2 = projection()

    def forward(self, x, cond=None, key_padding_mask=None, temperature=0.0):
        first = second = None
        if self.use_film and cond is not None:
            c = F.pad(cond, (0, self.d_cond - cond.size(1))).float()
            first, second = self.film1(c), self.film2(c)
            if temperature > 0:
                first = first + temperature * torch.randn_like(first)
                second = second + temperature * torch.randn_like(second)
        h = self.norm1(x, first)
        x = x + self.dropout(self.self_attn(h, h, h, key_padding_mask=key_padding_mask)[0])
        h = self.norm2(x, second)
        return x + self.dropout(self.linear2(self.dropout(F.relu(self.linear1(h)))))


class TransformerEncoder(nn.TransformerEncoder):
    def forward(self, x, cond, key_padding_mask, temperature):
        for layer in self.layers:
            x = layer(x, cond, key_padding_mask, temperature)
        return x


class Transformer(nn.Module):
    def __init__(self, num_elements, max_atoms, d_model, num_heads, dim_feedforward,
                 dropout, num_layers, d_cond, film_hidden, init_std, use_film: bool = True):
        super().__init__()
        self.max_atoms = max_atoms
        self.use_film = use_film
        self.element_embed = nn.Embedding(num_elements + 1, d_model, padding_idx=0)
        self.global_token = nn.Parameter(torch.randn(1, 1, d_model))
        # Keep the reserved condition type for compatibility.
        self.type_embed = nn.Embedding(3, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_atoms + 1, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=init_std)
        layer = TransformerEncoderLayer(d_model, num_heads, dim_feedforward, dropout,
                                        d_cond, film_hidden, use_film)
        self.encoder = TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        # Three cell lengths and three angles.
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 6))

    def forward(self, Z, cond=None, lengths=None, temperature=0.0):
        if Z.size(1) > self.max_atoms:
            raise ValueError("Sequence exceeds lattice.max_atoms")
        h = self.element_embed(Z)
        if temperature > 0:
            h = h + temperature * torch.randn_like(h)
        x = torch.cat((self.global_token.expand(len(Z), -1, -1), h), dim=1)
        mask = Z.eq(0) if lengths is None else torch.arange(Z.size(1), device=Z.device) >= lengths[:, None]
        types = F.pad(torch.ones_like(Z), (1, 0))
        x = x + self.pos_embed[:, :x.size(1)] + self.type_embed(types)
        # The finalized model conditions on atomic numbers, not external features.
        x = self.encoder(x, Z if self.use_film else None, F.pad(mask, (1, 0)), temperature)
        return self.head(x[:, 0])
