"""Training loop for the log-Euclidean SPD(3) conditional flow-matching lattice module."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from ..config import save_config
from ..data.dataset import Cache
from ..models.factory import build_lattice
from ..models.lattice_flow import best_of_k_shape_metrics, params_to_voigt_logg, verify_spd_roundtrip
from ..runtime import setup
from .optim import learning_rate, optimizer


def train_lattice_flow(cfg):
    """Train LatFlowModel with grouped AdamW, post-warmup EMA, and validation cell-shape selection."""
    device, dtype = setup(cfg)
    data, opts = cfg["data"], cfg["training"]
    directory = Path(opts["output_dir"])
    if (directory / "metrics.jsonl").exists() and not opts["overwrite"]:
        raise FileExistsError(
            f"Existing run at {directory}. Select a new training.output_dir "
            "or set training.overwrite=true"
        )
    save_config(cfg, directory)

    train_set, val_set = (
        Cache(Path(data["dir"]) / f"{split}.npz", data["max_atoms"], device)
        for split in ("train", "val")
    )
    v_tr, rt_err = verify_spd_roundtrip(train_set.p)
    v_va = params_to_voigt_logg(val_set.p)
    v_mean = v_tr.mean(dim=0, keepdim=True)
    v_std = v_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
    y_tr = (v_tr - v_mean) / v_std
    y_va = (v_va - v_mean) / v_std

    diag_path = Path(data["dir"]) / "diag.npy"
    diag_ids = np.load(diag_path) if diag_path.exists() else np.arange(len(val_set))
    diag_ids_t = torch.as_tensor(diag_ids, device=device, dtype=torch.long)
    z_diag = val_set.z[diag_ids_t]
    n_diag = val_set.n[diag_ids_t]
    p_diag_np = val_set.p[diag_ids_t].cpu().numpy()
    n_diag_np = n_diag.cpu().numpy()

    model = build_lattice(cfg).to(device)
    opt = optimizer(model, opts)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    epochs = int(opts["epochs"])
    batch_size = int(opts["batch_size"])
    val_batch_size = int(opts.get("val_batch_size", 256))
    n_draws = int(opts.get("n_draws", 8))
    p_uncond = float(opts.get("p_uncond", 0.10))
    target_noise = float(opts.get("target_noise", 0.0))
    ema_decay = float(opts.get("ema_decay", 0.997))
    eval_epochs = set(int(e) for e in opts.get("eval_epochs", [epochs]))
    eval_epochs.add(epochs)
    min_select_epoch = int(opts.get("min_select_epoch", 1))
    val_k = int(opts.get("val_k", 20))
    val_steps = int(opts.get("val_ode_steps", 24))
    val_taus = list(opts.get("val_taus", [0.50] * 2 + [0.80] * 6 + [1.00] * 8 + [1.20] * 4))
    if len(val_taus) != val_k:
        val_taus = [1.0] * val_k

    total_steps = math.ceil(len(train_set) / batch_size) * epochs
    warmup_steps = round(float(opts["warmup_fraction"]) * total_steps)
    ema_sd = None
    best_score = -math.inf
    best_ep = 0
    step = 0
    last_record = None

    with (directory / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            start = time.monotonic()
            model.train()
            order = np.random.default_rng([cfg["seed"], epoch]).permutation(len(train_set))
            loss_sum = 0.0
            n_seen = 0
            for i in range(0, len(order), batch_size):
                idx = torch.as_tensor(order[i : i + batch_size], device=device, dtype=torch.long)
                step += 1
                lr = learning_rate(step, total_steps, opts)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                    loss = model.flow_loss(
                        train_set.z[idx],
                        train_set.n[idx],
                        y_tr[idx],
                        n_draws=n_draws,
                        p_uncond=p_uncond,
                        target_noise=target_noise,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(
                    model.parameters(), opts["grad_clip"], error_if_nonfinite=not scaler.is_enabled()
                )
                scaler.step(opt)
                scaler.update()

                loss_sum += float(loss.detach()) * len(idx)
                n_seen += len(idx)

                if ema_decay > 0.0:
                    if step == warmup_steps or (warmup_steps == 0 and step == 1):
                        ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    elif step > warmup_steps and ema_sd is not None:
                        with torch.no_grad():
                            for k, v in model.state_dict().items():
                                if v.is_floating_point():
                                    ema_sd[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)
                                else:
                                    ema_sd[k].copy_(v)

            record = dict(
                epoch=epoch,
                step=step,
                lr=lr,
                run_id=cfg["runtime"]["run_id"],
                train_loss=loss_sum / max(n_seen, 1),
                roundtrip_err=rt_err,
                seconds=time.monotonic() - start,
            )

            save_names = []
            if epoch in opts.get("save_epochs", []):
                save_names.append(f"ep{epoch}")
            if epoch == epochs:
                save_names.append("last")

            cur_raw = None
            if epoch in eval_epochs or save_names:
                model.eval()
                if ema_sd is not None:
                    cur_raw = {k: v.clone() for k, v in model.state_dict().items()}
                    model.load_state_dict({k: v.to(cur_raw[k].dtype) for k, v in ema_sd.items()}, strict=True)

            if epoch in eval_epochs:
                with torch.no_grad():
                    torch.manual_seed(777)
                    val_loss = 0.0
                    for i in range(0, len(val_set), val_batch_size):
                        end = min(i + val_batch_size, len(val_set))
                        val_loss += (
                            float(
                                model.flow_loss(
                                    val_set.z[i:end],
                                    val_set.n[i:end],
                                    y_va[i:end],
                                    n_draws=4,
                                    p_uncond=0.0,
                                )
                            )
                            * (end - i)
                        )
                    val_loss /= max(len(val_set), 1)
                    sampled = model.sample_lattices(
                        z_diag,
                        n_diag,
                        v_mean,
                        v_std,
                        taus=val_taus,
                        n_steps=val_steps,
                        use_sobol=True,
                        seed=92000000,
                        batch_size=val_batch_size,
                    )
                    shape = best_of_k_shape_metrics(sampled, p_diag_np, n_diag_np)
                score = shape["tight_shape_hit_all"] + 0.5 * shape["tight_shape_hit_11_20"]
                record.update(val_loss=val_loss, shape_score=score, **shape)
                if epoch >= min_select_epoch and score > best_score:
                    best_score = score
                    best_ep = epoch
                    save_names.append("best_flow")

            if save_names:
                payload = dict(
                    **record,
                    best_ep=best_ep if "best_flow" in save_names else epoch,
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    v_mean=v_mean.detach().cpu(),
                    v_std=v_std.detach().cpu(),
                )
                for name in save_names:
                    tmp = directory / f"{name}.tmp"
                    torch.save(payload, tmp)
                    tmp.replace(directory / f"{name}.pt")

            if cur_raw is not None:
                model.load_state_dict(cur_raw, strict=True)

            line = json.dumps(record, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            last_record = record

    return last_record
