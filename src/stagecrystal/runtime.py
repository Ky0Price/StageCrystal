"""Runtime selection, independent of the job launcher."""
import multiprocessing as mp
import os
import random
from uuid import uuid4

import numpy as np


def workers(options):
    n = options["num_workers"]
    return (os.cpu_count() or 1) if n == "auto" else int(n)


def parallel_map(func, rows, options):
    count = workers(options)
    if count <= 1:
        return list(map(func, rows))
    method = "spawn" if os.name == "nt" else options["start_method"]
    with mp.get_context(method).Pool(min(count, len(rows))) as pool:
        return list(pool.imap(func, rows, chunksize=options["chunksize"]))


def setup(cfg):
    import torch

    opts = cfg["runtime"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if opts["run_id"] == "auto":
        opts["run_id"] = uuid4().hex
    opts["num_workers"] = workers(opts)
    if opts["device"] == "auto":
        opts["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(opts["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    if opts["precision"] == "auto":
        opts["precision"] = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[opts["precision"]]
    return device, dtype
