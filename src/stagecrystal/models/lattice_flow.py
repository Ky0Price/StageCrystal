"""Log-Euclidean SPD(3) metric-tensor transforms and conditional flow-matching lattice head."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .lattice import Transformer

SQRT2 = math.sqrt(2.0)


def params_to_voigt_logg(p: torch.Tensor) -> torch.Tensor:
    """Map lattice parameters [a, b, c, alpha, beta, gamma] to Voigt log(G) in R^6."""
    orig_device = p.device
    p64 = p.detach().cpu().to(torch.float64)
    a, b, c = p64[..., 0], p64[..., 1], p64[..., 2]
    rad = math.pi / 180.0
    ca = torch.cos(p64[..., 3] * rad)
    cb = torch.cos(p64[..., 4] * rad)
    cg = torch.cos(p64[..., 5] * rad)

    metric = torch.empty(p64.shape[:-1] + (3, 3), dtype=torch.float64, device=p64.device)
    metric[..., 0, 0] = a * a
    metric[..., 1, 1] = b * b
    metric[..., 2, 2] = c * c
    metric[..., 0, 1] = metric[..., 1, 0] = a * b * cg
    metric[..., 0, 2] = metric[..., 2, 0] = a * c * cb
    metric[..., 1, 2] = metric[..., 2, 1] = b * c * ca

    evals, evecs = torch.linalg.eigh(metric)
    log_evals = torch.log(evals.clamp(min=1e-8))
    log_g = (evecs * log_evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)

    voigt = torch.stack(
        [
            log_g[..., 0, 0],
            log_g[..., 1, 1],
            log_g[..., 2, 2],
            SQRT2 * log_g[..., 0, 1],
            SQRT2 * log_g[..., 0, 2],
            SQRT2 * log_g[..., 1, 2],
        ],
        dim=-1,
    )
    return voigt.to(device=orig_device, dtype=torch.float32)


def voigt_logg_to_params(
    v: torch.Tensor, min_log_eig: float = -3.0, max_log_eig: float = 10.0
) -> torch.Tensor:
    """Map Voigt log(G) in R^6 to strictly positive-definite lattice parameters [a, b, c, alpha, beta, gamma]."""
    orig_device = v.device
    v64 = v.detach().cpu().to(torch.float64)
    log_g = torch.empty(v64.shape[:-1] + (3, 3), dtype=torch.float64, device=v64.device)
    log_g[..., 0, 0] = v64[..., 0]
    log_g[..., 1, 1] = v64[..., 1]
    log_g[..., 2, 2] = v64[..., 2]
    log_g[..., 0, 1] = log_g[..., 1, 0] = v64[..., 3] / SQRT2
    log_g[..., 0, 2] = log_g[..., 2, 0] = v64[..., 4] / SQRT2
    log_g[..., 1, 2] = log_g[..., 2, 1] = v64[..., 5] / SQRT2

    evals, evecs = torch.linalg.eigh(log_g)
    exp_evals = torch.exp(evals.clamp(min=min_log_eig, max=max_log_eig))
    metric = (evecs * exp_evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)

    a = torch.sqrt(metric[..., 0, 0].clamp(min=1e-8))
    b = torch.sqrt(metric[..., 1, 1].clamp(min=1e-8))
    c = torch.sqrt(metric[..., 2, 2].clamp(min=1e-8))
    deg = 180.0 / math.pi
    alpha = torch.acos((metric[..., 1, 2] / (b * c)).clamp(-0.999999, 0.999999)) * deg
    beta = torch.acos((metric[..., 0, 2] / (a * c)).clamp(-0.999999, 0.999999)) * deg
    gamma = torch.acos((metric[..., 0, 1] / (a * b)).clamp(-0.999999, 0.999999)) * deg
    return torch.stack([a, b, c, alpha, beta, gamma], dim=-1).to(device=orig_device, dtype=torch.float32)


def verify_spd_roundtrip(p: torch.Tensor, max_tol: float = 1e-3):
    """Transform lattice parameters to Voigt log(G) and assert round-trip fidelity."""
    voigt = params_to_voigt_logg(p)
    recovered = voigt_logg_to_params(voigt)
    err = float((recovered - p.to(recovered.device)).abs().max().item())
    if err >= max_tol:
        raise ValueError(f"SPD(3) round-trip max error {err:.2e} exceeds tolerance {max_tol:.2e}")
    return voigt, err


def best_of_k_shape_metrics(P_k: np.ndarray, P_gt: np.ndarray, lengths: np.ndarray):
    """Compute scale-invariant cell-shape coverage metrics over K sampled lattices per crystal."""
    def _shape_features(p):
        abc = np.clip(p[..., :3], 1e-3, None)
        ang = np.deg2rad(np.clip(p[..., 3:], 1.0, 179.0))
        ca = np.cos(ang)
        g = np.clip(1.0 + 2.0 * ca[..., 0] * ca[..., 1] * ca[..., 2] - np.sum(ca ** 2, axis=-1), 1e-6, None)
        vol = abc[..., 0] * abc[..., 1] * abc[..., 2] * np.sqrt(g)
        scale = np.cbrt(vol)[..., None]
        return abc / scale, p[..., 3:]

    gt_abc, gt_ang = _shape_features(P_gt)
    pr_abc, pr_ang = _shape_features(P_k)
    rel_abc = np.mean(np.abs(pr_abc - gt_abc[:, None, :]) / gt_abc[:, None, :], axis=-1)
    mae_ang = np.mean(np.abs(pr_ang - gt_ang[:, None, :]), axis=-1)
    best_k = np.argmin(rel_abc + mae_ang / 180.0, axis=1)
    idx = np.arange(len(P_gt))
    best_abc = rel_abc[idx, best_k]
    best_ang = mae_ang[idx, best_k]
    tight = (best_abc < 0.03) & (best_ang < 3.0)
    large = lengths >= 11
    return dict(
        best_rel_abc_med=round(float(np.median(best_abc)), 4),
        best_rel_abc_mean=round(float(np.mean(best_abc)), 4),
        best_ang_med=round(float(np.median(best_ang)), 2),
        best_ang_mean=round(float(np.mean(best_ang)), 2),
        tight_shape_hit_all=round(100.0 * float(tight.mean()), 2),
        tight_shape_hit_11_20=round(100.0 * float(tight[large].mean()), 2) if large.any() else 0.0,
        best_ang_med_11_20=round(float(np.median(best_ang[large])), 2) if large.any() else 0.0,
    )


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNBlock(nn.Module):
    """Residual MLP block with zero-initialized adaptive layer normalization (AdaLN-Zero)."""

    def __init__(self, dim: int, hidden_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        layers = [nn.Linear(dim, dim * hidden_mult), nn.SiLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dim * hidden_mult, dim))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class LatFlowModel(nn.Module):
    """Composition-conditioned flow-matching lattice generator on log-Euclidean SPD(3)."""

    def __init__(
        self,
        num_elements: int = 118,
        max_atoms: int = 80,
        d_model: int = 384,
        num_heads: int = 12,
        dim_feedforward: int = 1536,
        dropout: float = 0.15,
        num_layers: int = 9,
        d_cond: int = 80,
        film_hidden: int = 512,
        init_std: float = 0.02,
        use_film: bool = True,
        n_flow_blocks: int = 4,
        d_flow: int = 384,
        flow_dropout: float = 0.0,
        emb_dropout: float = 0.0,
        pool_mode: str = "global_mean_max",
        num_cond: int = 0,
    ):
        super().__init__()
        if pool_mode not in ("global_mean_max", "global_mean"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode!r}")
        self.max_atoms = max_atoms
        self.use_film = use_film
        self.d_flow = d_flow
        self.pool_mode = pool_mode
        self.encoder_backbone = Transformer(
            num_elements=num_elements,
            max_atoms=max_atoms,
            d_model=d_model,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_layers=num_layers,
            d_cond=d_cond,
            film_hidden=film_hidden,
            init_std=init_std,
            use_film=use_film,
            num_cond=num_cond,
        )
        self.encoder_backbone.head = nn.Identity()
        self.emb_drop = nn.Dropout(emb_dropout) if emb_dropout > 0.0 else nn.Identity()

        ctx_in_dim = 3 * d_model if pool_mode == "global_mean_max" else 2 * d_model
        ctx_layers = [nn.Linear(ctx_in_dim, d_flow), nn.LayerNorm(d_flow), nn.SiLU()]
        if flow_dropout > 0.0:
            ctx_layers.append(nn.Dropout(flow_dropout))
        ctx_layers.append(nn.Linear(d_flow, d_flow))
        self.ctx_proj = nn.Sequential(*ctx_layers)

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmb(d_flow),
            nn.Linear(d_flow, d_flow),
            nn.SiLU(),
            nn.Linear(d_flow, d_flow),
        )
        self.y_in = nn.Sequential(
            nn.Linear(6, d_flow),
            nn.SiLU(),
            nn.Linear(d_flow, d_flow),
        )
        self.blocks = nn.ModuleList(
            [AdaLNBlock(d_flow, hidden_mult=2, dropout=flow_dropout) for _ in range(n_flow_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_flow, elementwise_affine=False)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_flow, 2 * d_flow))
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        self.v_out = nn.Linear(d_flow, 6)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def encode_composition(self, Z: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Encode atomic-number sequences into pooled composition context vectors."""
        m = self.encoder_backbone
        device = Z.device
        batch, width = Z.shape
        if width > self.max_atoms:
            raise ValueError("Sequence exceeds lattice.max_atoms")

        atom_emb = self.emb_drop(m.element_embed(Z))
        global_token = m.global_token.expand(batch, -1, -1)
        out = torch.cat((global_token, atom_emb), dim=1)
        total_len = out.size(1)
        out = out + m.pos_embed[:, :total_len]

        atom_mask = torch.arange(width, device=device).unsqueeze(0) >= lengths.unsqueeze(1)
        global_mask = torch.zeros(batch, 1, dtype=torch.bool, device=device)
        key_padding_mask = torch.cat((global_mask, atom_mask), dim=1)

        type_ids = torch.ones(total_len, device=device, dtype=torch.long)
        type_ids[0] = 0
        out = out + m.type_embed(type_ids.unsqueeze(0).expand(batch, -1))

        film_cond = Z.clone() if self.use_film else None
        out = m.encoder(out, film_cond, key_padding_mask, 0.0)
        h_global = out[:, 0]
        h_atoms = out[:, 1:]
        valid = (~atom_mask).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        h_mean = (h_atoms * valid).sum(dim=1) / denom
        if self.pool_mode == "global_mean":
            return self.ctx_proj(torch.cat((h_global, h_mean), dim=-1))
        h_max_in = h_atoms.masked_fill(~valid, -1e4)
        h_max = torch.where(
            lengths.unsqueeze(-1) > 0, h_max_in.max(dim=1).values, torch.zeros_like(h_global)
        )
        return self.ctx_proj(torch.cat((h_global, h_mean, h_max), dim=-1))

    def predict_velocity(self, y_t: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Predict conditional velocity field v_theta(y_t, t, ctx) in standardized log-Euclidean space."""
        c = ctx + self.time_emb(t)
        x = self.y_in(y_t)
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.v_out(x)

    def flow_loss(
        self,
        Z: torch.Tensor,
        lengths: torch.Tensor,
        y1: torch.Tensor,
        n_draws: int = 8,
        p_uncond: float = 0.10,
        target_noise: float = 0.0,
    ) -> torch.Tensor:
        """Straight-line conditional flow-matching MSE with multi-draw variance reduction."""
        batch = Z.size(0)
        if self.training and p_uncond > 0.0:
            drop = torch.rand(batch, device=Z.device) < p_uncond
            z_in = torch.where(drop.unsqueeze(1), torch.zeros_like(Z), Z)
            len_in = torch.where(drop, torch.zeros_like(lengths), lengths)
        else:
            z_in, len_in = Z, lengths
        ctx = self.encode_composition(z_in, len_in)
        ctx_r = ctx.unsqueeze(1).expand(batch, n_draws, -1).reshape(batch * n_draws, -1)
        y1_r = y1.unsqueeze(1).expand(batch, n_draws, -1).reshape(batch * n_draws, 6)
        if self.training and target_noise > 0.0:
            y1_r = y1_r + target_noise * torch.randn_like(y1_r)

        t = torch.sigmoid(torch.randn(batch * n_draws, device=Z.device, dtype=torch.float32))
        t = t.clamp(1e-4, 1.0 - 1e-4)
        y0 = torch.randn_like(y1_r)
        yt = (1.0 - t.unsqueeze(-1)) * y0 + t.unsqueeze(-1) * y1_r
        pred_v = self.predict_velocity(yt, t, ctx_r)
        return F.mse_loss(pred_v.float(), (y1_r - y0).float())

    @torch.no_grad()
    def integrate_ode(
        self,
        ctx_cond: torch.Tensor,
        y_init: torch.Tensor,
        cfg_weights: torch.Tensor | None = None,
        ctx_uncond: torch.Tensor | None = None,
        n_steps: int = 32,
        chunk: int = 4096,
    ) -> torch.Tensor:
        """Integrate probability-flow ODE from t=0 to t=1 using 2nd-order Heun steps plus final Euler step."""
        device = ctx_cond.device
        total = y_init.size(0)
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
        out_y = torch.empty_like(y_init)

        for lo in range(0, total, chunk):
            hi = min(lo + chunk, total)
            yc = y_init[lo:hi].clone()
            cc = ctx_cond[lo:hi]
            wc = None if cfg_weights is None else cfg_weights[lo:hi]
            has_cfg = wc is not None and ctx_uncond is not None and bool((wc != 1.0).any().item())
            for step_idx in range(n_steps):
                t0, t1 = ts[step_idx], ts[step_idx + 1]
                dt = t1 - t0
                t_vec0 = torch.full((len(yc),), float(t0), device=device, dtype=torch.float32)
                v0_c = self.predict_velocity(yc, t_vec0, cc).float()
                if has_cfg:
                    v0_u = self.predict_velocity(yc, t_vec0, ctx_uncond.expand(len(yc), -1)).float()
                    v0 = v0_u + wc * (v0_c - v0_u)
                else:
                    v0 = v0_c
                y_euler = yc + dt * v0
                if step_idx < n_steps - 1:
                    t_vec1 = torch.full((len(yc),), float(t1), device=device, dtype=torch.float32)
                    v1_c = self.predict_velocity(y_euler, t_vec1, cc).float()
                    if has_cfg:
                        v1_u = self.predict_velocity(
                            y_euler, t_vec1, ctx_uncond.expand(len(yc), -1)
                        ).float()
                        v1 = v1_u + wc * (v1_c - v1_u)
                    else:
                        v1 = v1_c
                    yc = yc + 0.5 * dt * (v0 + v1)
                else:
                    yc = y_euler
            out_y[lo:hi] = yc
        return out_y

    @torch.no_grad()
    def sample_lattices(
        self,
        Z: torch.Tensor,
        lengths: torch.Tensor,
        v_mean: torch.Tensor,
        v_std: torch.Tensor,
        taus: torch.Tensor | list[float],
        cfgs: torch.Tensor | list[float] | None = None,
        n_steps: int = 32,
        use_sobol: bool = False,
        seed: int = 92000000,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Sample K strictly positive-definite lattices per crystal via Heun/Euler ODE integration.

        Parameters
        ----------
        taus : tensor or list
            Either shape (K,) shared across all crystals or shape (N, K) per-crystal prior scales.
            Passing tau=0.0 yields deterministic y_0 = 0 integration.
        cfgs : tensor or list, optional
            Either shape (K,) or shape (N, K) classifier-free guidance weights (1.0 disables CFG).
        """
        self.eval()
        device = Z.device
        num_targets = len(Z)

        tau_t = torch.as_tensor(taus, device=device, dtype=torch.float32)
        if tau_t.dim() == 1:
            tau_mat = tau_t.unsqueeze(0).expand(num_targets, -1)
        else:
            tau_mat = tau_t
        attempts = tau_mat.size(1)

        if cfgs is None:
            cfg_mat = torch.ones((num_targets, attempts), device=device, dtype=torch.float32)
        else:
            cfg_t = torch.as_tensor(cfgs, device=device, dtype=torch.float32)
            cfg_mat = cfg_t.unsqueeze(0).expand(num_targets, -1) if cfg_t.dim() == 1 else cfg_t

        ctx_chunks = [
            self.encode_composition(Z[i : i + batch_size], lengths[i : i + batch_size]).float()
            for i in range(0, num_targets, batch_size)
        ]
        ctx_cond = torch.cat(ctx_chunks, dim=0)

        need_uncond = bool((cfg_mat != 1.0).any().item())
        if need_uncond:
            z0 = torch.zeros((1, Z.size(1)), dtype=Z.dtype, device=device)
            l0 = torch.zeros((1,), dtype=lengths.dtype, device=device)
            ctx_uncond = self.encode_composition(z0, l0).float()
        else:
            ctx_uncond = None

        if bool((tau_mat == 0.0).all().item()):
            eps = torch.zeros((num_targets, attempts, 6), device=device, dtype=torch.float32)
        elif use_sobol:
            eng = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=seed)
            base_pts = eng.draw(attempts)
            gen_cpu = torch.Generator()
            gen_cpu.manual_seed(seed + 31)
            shifts = torch.rand((num_targets, 1, 6), generator=gen_cpu)
            u_all = ((base_pts.unsqueeze(0) + shifts) % 1.0).clamp(1e-5, 1.0 - 1e-5)
            eps = (math.sqrt(2.0) * torch.erfinv(2.0 * u_all - 1.0)).to(device)
        else:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 31)
            eps = torch.randn((num_targets, attempts, 6), generator=gen, device=device, dtype=torch.float32)

        y_flat = (eps * tau_mat.unsqueeze(-1)).reshape(num_targets * attempts, 6)
        ctx_flat = ctx_cond.unsqueeze(1).expand(num_targets, attempts, -1).reshape(num_targets * attempts, -1)
        cfg_flat = cfg_mat.reshape(num_targets * attempts, 1)

        out_y = self.integrate_ode(ctx_flat, y_flat, cfg_flat, ctx_uncond, n_steps=n_steps)
        v_mean_d = v_mean.to(device=device, dtype=torch.float32)
        v_std_d = v_std.to(device=device, dtype=torch.float32)
        v_out = out_y.view(num_targets, attempts, 6) * v_std_d + v_mean_d
        return voigt_logg_to_params(v_out).cpu().numpy()
