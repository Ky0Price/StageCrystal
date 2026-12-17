"""Fixed-shape integer feedback decoder with optional CUDA Graph capture."""
import warnings

import torch
from torch.nn import functional as F


class Decoder:
    @torch.no_grad()
    def __init__(self, model, z, lattice, use_cuda_graph="auto", graph_warmup=None):
        if model.training:
            raise ValueError("Call model.eval() before decoding")
        if use_cuda_graph not in ("auto", True, False):
            raise ValueError("Invalid use_cuda_graph")
        self.m = model
        self.pos = torch.arange(3 * z.size(1), device=z.device)
        self.t = torch.zeros(1, dtype=torch.long, device=z.device)
        self.prev = z.new_zeros((len(z), 1))
        self.blocks = []
        self.refresh(z, lattice)
        self.graph = None
        if z.is_cuda and use_cuda_graph is not False:
            try:
                self._capture(graph_warmup)
            except (RuntimeError, AttributeError, NotImplementedError) as exc:
                warnings.warn(f"CUDA Graph unavailable, using eager decoding: {exc}")

    def _capture(self, warmup):
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for _ in range(warmup if warmup is not None else 1):
                    self.step()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.scores = self.step()
                graph.replay()
                stream.synchronize()
                self.graph = graph
        finally:
            caller.wait_stream(stream)

    def heads(self, x):
        return x.view(len(x), -1, self.m.n_head, self.m.d_head).transpose(1, 2)

    def merge(self, x):
        return x.transpose(1, 2).reshape(len(x), -1, self.m.d_model)

    @torch.no_grad()
    def refresh(self, z, lattice):
        m = self.m
        context, mask = m.condition(z, lattice)
        initial = not self.blocks
        if initial:
            self.mask = mask[:, None, None, :]
            self.pe = m.positions(z).clone(memory_format=torch.contiguous_format)
        else:
            self.mask.copy_(mask[:, None, None, :])
            self.pe.copy_(m.positions(z))
        for i, layer in enumerate(m.layers):
            ca = layer.cross_attn
            k, v = F.linear(context, ca.in_proj_weight[m.d_model:],
                            ca.in_proj_bias[m.d_model:]).chunk(2, -1)
            if initial:
                cache = k.new_zeros((len(z), m.n_head, len(self.pos), m.d_head))
                self.blocks.append((layer, self.heads(k).contiguous(), self.heads(v).contiguous(),
                                    cache, torch.zeros_like(cache)))
            else:
                self.blocks[i][1].copy_(self.heads(k))
                self.blocks[i][2].copy_(self.heads(v))

    def step(self):
        m = self.m
        h = torch.where(self.t == 0, m.bos_embed, m.coord_embed(self.prev))
        x = m.ln_embed(h + self.pe.index_select(1, self.t))
        future = self.pos > self.t
        for layer, k, v, ks, vs in self.blocks:
            a = layer.attn
            y = layer.ln1(x) * layer.ln_scale
            ks.index_copy_(2, self.t, self.heads(a.k_proj(y)))
            vs.index_copy_(2, self.t, self.heads(a.v_proj(y)))
            scores = (self.heads(a.q_proj(y)) @ ks.transpose(-2, -1)).float() * a.scale
            prob = scores.masked_fill(future, -torch.inf).softmax(-1).to(vs.dtype)
            x = x + a.out_proj(self.merge(prob @ vs))
            ca = layer.cross_attn
            q = self.heads(F.linear(layer.ln_cross(x), ca.in_proj_weight[:m.d_model],
                                    ca.in_proj_bias[:m.d_model]))
            scores = (q * m.d_head ** -0.5) @ k.transpose(-2, -1)
            prob = scores.float().masked_fill(self.mask, -torch.inf).softmax(-1).to(v.dtype)
            x = x + ca.out_proj(self.merge(prob @ v))
            x = x + layer.ff(layer.ln2(x))
        return m.lm_head(m.ln_f(x))[:, 0]

    @torch.no_grad()
    def predict(self, t, prev):
        if prev.dtype != torch.long or prev.shape != self.prev.shape:
            raise ValueError("Expected integer feedback of shape [batch, 1]")
        self.t.fill_(t)
        self.prev.copy_(prev)
        if self.graph is not None:
            try:
                self.graph.replay()
                return self.scores
            except RuntimeError as exc:
                warnings.warn(f"Switching to eager decoding: {exc}")
                self.graph = None
        return self.step()

    @torch.no_grad()
    def check_parity(self, z, lattice, lengths):
        self.refresh(z, lattice)
        ids = torch.arange(len(z) * len(self.pos), device=z.device).view(len(z), -1) % self.m.num_bins
        ids[:, 0] = 0
        ref = self.m(z, lattice, ids)
        fast = self.m.forward_sdpa(z, lattice, ids)
        outputs, echoes = [], []
        for t in range(len(self.pos)):
            outputs.append(self.predict(t, ids[:, t:t+1]).clone())
            echoes.append(self.prev.clone())
        valid = self.pos < 3 * lengths[:, None]

        def error(x):
            return (x[valid].float() - ref[valid].float()).abs().max().item()

        return dict(cache_max=error(torch.stack(outputs, 1)), sdpa_max=error(fast),
                    drift=int((torch.cat(echoes, 1) != ids).sum()), graph=self.graph is not None)

    @torch.no_grad()
    def sample(self, z, lattice, steps, temperature, top_k, seed, pinned=False):
        torch.manual_seed(seed)
        self.refresh(z, lattice)
        ids = z.new_zeros((len(z), len(self.pos) + 1))
        for t in range(steps):
            logits = self.predict(t, ids[:, t:t+1])
            nxt = self.m.sample_logits(logits.float(), temperature, top_k)
            if not pinned or t >= 3:
                ids[:, t+1] = nxt
        return ids[:, 1:].float().reshape(len(z), -1, 3) / self.m.num_bins
