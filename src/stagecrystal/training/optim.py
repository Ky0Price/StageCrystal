"""Shared optimization, epoch accounting and atomic checkpoint writes."""
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from ..config import save_config
from ..data.dataset import Cache
from ..runtime import setup


def optimizer(model, options):
    mode = options.get("weight_decay_mode", "grouped")
    if mode == "all":
        return torch.optim.AdamW(
            model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"],
            fused=next(model.parameters()).is_cuda,
        )
    if mode != "grouped":
        raise ValueError(f"Unknown weight_decay_mode: {mode!r}")
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    decay, other = [], []
    for name, p in model.named_parameters():
        use = p.ndim == 2 and id(p) not in embeddings and not name.endswith("bias")
        (decay if use else other).append(p)
    groups = [dict(params=decay, weight_decay=options["weight_decay"]),
              dict(params=other, weight_decay=0.0)]
    return torch.optim.AdamW(groups, lr=options["lr"], fused=next(model.parameters()).is_cuda)


def learning_rate(step, total, options):
    peak, floor = options["lr"], options["min_lr"]
    warmup = round(options["warmup_fraction"] * total)
    if warmup > 0 and step <= warmup:
        return peak * step / warmup
    phase = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return floor + (peak - floor) * (1 + math.cos(math.pi * phase)) / 2


def train(cfg, build, epoch_batches, batch_loss, validate, metric):
    device, dtype = setup(cfg)
    data, opts = cfg["data"], cfg["training"]
    directory = Path(opts["output_dir"])
    if (directory / "metrics.jsonl").exists() and not opts["overwrite"]:
        raise FileExistsError(f"Existing run at {directory}. Select a new training.output_dir "
                              "or set training.overwrite=true")
    save_config(cfg, directory)
    train_set, val_set = (Cache(Path(data["dir"]) / f"{s}.npz", data["max_atoms"], device)
                          for s in ("train", "val"))
    model = build(cfg).to(device)
    opt = optimizer(model, opts)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    total = math.ceil(len(train_set) / opts["batch_size"]) * opts["epochs"]
    step, best = 0, math.inf
    with (directory / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, opts["epochs"] + 1):
            start = time.monotonic()
            model.train()
            sums = torch.zeros(2, device=device, dtype=torch.float64)
            for batch in epoch_batches(train_set, cfg, epoch):
                step += 1
                lr = learning_rate(step, total, opts)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                    loss, weight = batch_loss(model, batch, opts)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), opts["grad_clip"],
                                         error_if_nonfinite=not scaler.is_enabled())
                scaler.step(opt)
                scaler.update()
                sums[0] += loss.detach().double() * weight
                sums[1] += weight
            model.eval()
            with torch.no_grad():
                metrics = validate(model, val_set, opts)
            record = dict(epoch=epoch, step=step, lr=lr, run_id=cfg["runtime"]["run_id"],
                          train_loss=float(sums[0] / sums[1]), seconds=time.monotonic()-start, **metrics)
            line = json.dumps(record, allow_nan=False)
            names = []
            if epoch in opts["save_epochs"]:
                names.append(f"ep{epoch}")
            if epoch == opts["epochs"]:
                names.append("last")
            if metrics[metric] < best:
                best = metrics[metric]
                names.append(f"best_{metric}")
            for name in names:
                tmp = directory / f"{name}.tmp"
                torch.save(dict(**record, state_dict=model.state_dict()), tmp)
                tmp.replace(directory / f"{name}.pt")
            print(line, file=log, flush=True)
            print(line, flush=True)
    return record
