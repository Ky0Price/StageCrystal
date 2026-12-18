"""Property-conditioned autoregressive chemical composition decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def build_composition_sequence(z, lengths, bos, eos, pad=0):
    """Wrap padded atomic numbers [B, L] into [BOS, Z_1, ..., Z_n, EOS, PAD...]."""
    batch, width = z.shape
    seq_len = width + 2
    seq = torch.full((batch, seq_len), pad, device=z.device, dtype=z.dtype)
    seq[:, 0] = bos
    seq[:, 1:width + 1] = z
    eos_pos = lengths + 1
    seq[torch.arange(batch, device=z.device), eos_pos] = eos
    positions = torch.arange(seq_len, device=z.device).unsqueeze(0)
    seq[positions > eos_pos[:, None]] = pad
    return seq


def parse_composition_tokens(tokens, bos, eos, pad=0, max_atoms=None):
    """Extract positive atomic numbers between BOS and EOS into padded [B, Lmax] and lengths."""
    batch = tokens.size(0)
    device = tokens.device
    sequences, lengths = [], []
    max_len = 0
    for b in range(batch):
        valid = tokens[b][tokens[b] != pad]
        if valid.numel() == 0:
            parsed = torch.empty(0, device=device, dtype=tokens.dtype)
        else:
            bos_pos = (valid == bos).nonzero(as_tuple=True)[0]
            if bos_pos.numel() > 0:
                valid = valid[int(bos_pos[0].item()) + 1:]
            eos_pos = (valid == eos).nonzero(as_tuple=True)[0]
            if eos_pos.numel() > 0:
                valid = valid[:int(eos_pos[0].item())]
            parsed = valid[(valid != bos) & (valid != eos)]
            if max_atoms is not None and parsed.numel() > max_atoms:
                parsed = parsed[:max_atoms]
        sequences.append(parsed)
        lengths.append(int(parsed.numel()))
        max_len = max(max_len, int(parsed.numel()))
    z_out = torch.full((batch, max_len), pad, device=device, dtype=tokens.dtype)
    for b, seq in enumerate(sequences):
        if seq.numel() > 0:
            z_out[b, :seq.numel()] = seq
    return z_out, torch.tensor(lengths, device=device, dtype=torch.long)


class CompositionDecoder(nn.Module):
    def __init__(self, num_elements=118, max_atoms=80, num_cond=0, d_model=256,
                 nhead=8, num_layers=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.PAD = 0
        self.num_elements = num_elements
        self.BOS = num_elements + 1
        self.EOS = num_elements + 2
        self.vocab_size = num_elements + 3
        self.max_atoms = max_atoms
        self.num_cond = num_cond
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        self.element_embed = nn.Embedding(self.vocab_size, d_model, padding_idx=self.PAD)
        if num_cond > 0:
            self.cond_embed = nn.Linear(1, d_model)
        self.type_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Embedding(max_atoms + num_cond + 8, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.vocab_size),
        )

    @staticmethod
    def _causal_mask(length, device):
        return torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, Z, cond=None, return_loss=False):
        batch, seq_len = Z.shape
        device = Z.device
        atom_emb = self.element_embed(Z) + self.type_embed(
            torch.ones((batch, seq_len), device=device, dtype=torch.long)
        )
        tokens = []
        num_prefix = 0
        if self.num_cond > 0 and cond is not None:
            if cond.dim() == 1:
                cond = cond.unsqueeze(-1)
            cond_emb = self.cond_embed(cond.unsqueeze(-1)) + self.type_embed(
                torch.zeros((batch, cond.size(1)), device=device, dtype=torch.long)
            )
            tokens.append(cond_emb)
            num_prefix = cond_emb.size(1)
        tokens.append(atom_emb)
        x = torch.cat(tokens, dim=1)
        total_len = x.size(1)
        x = x + self.pos_embed(torch.arange(total_len, device=device).unsqueeze(0))

        causal_mask = self._causal_mask(total_len, device)
        atom_pad = Z.eq(self.PAD)
        if num_prefix > 0:
            prefix_pad = torch.zeros((batch, num_prefix), device=device, dtype=torch.bool)
            key_padding_mask = torch.cat((prefix_pad, atom_pad), dim=1)
        else:
            key_padding_mask = atom_pad

        x = self.decoder(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        logits = self.head(x[:, num_prefix:])
        if not return_loss:
            return logits
        pred = logits[:, :-1]
        target = Z[:, 1:]
        loss = F.cross_entropy(pred.reshape(-1, pred.size(-1)), target.reshape(-1), ignore_index=self.PAD)
        return logits, loss

    @torch.no_grad()
    def generate(self, batch_size=1, cond=None, temperature=1.0, top_k=5, max_len=None):
        if cond is not None:
            device = cond.device
            batch = cond.size(0)
        else:
            device = next(self.parameters()).device
            batch = batch_size
        steps = self.max_atoms if max_len is None else max_len
        z = torch.full((batch, 1), self.BOS, device=device, dtype=torch.long)
        finished = torch.zeros(batch, device=device, dtype=torch.bool)
        for step in range(steps):
            logits = self.forward(z, cond=cond)[:, -1].float()
            logits[:, self.PAD] = -torch.inf
            logits[:, self.BOS] = -torch.inf
            if step == 0:
                logits[:, self.EOS] = -torch.inf
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    values, indices = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                    probs = F.softmax(values, dim=-1)
                    next_token = indices.gather(-1, torch.multinomial(probs, 1))
                else:
                    next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
            next_token = torch.where(finished[:, None], torch.full_like(next_token, self.PAD), next_token)
            z = torch.cat((z, next_token), dim=1)
            finished |= next_token.squeeze(-1).eq(self.EOS)
            if finished.all():
                break
        return z
