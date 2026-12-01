"""Bonus · gloo all-reduce on CPU vs the ring formula  T = 2(N-1)/N * S / B.

Run from the repo root:   python submission/bonus/allreduce_gloo.py
Writes results/bonus/allreduce_gloo.json.

How it is measured (one laptop, processes talk over loopback TCP):
  * B  (bytes/s) : point-to-point bandwidth between two ranks, from a send/recv ping-pong
                   of the largest message (one-way time = round trip / 2).
  * T  (s)       : median wall time of dist.all_reduce(SUM) on a float32 tensor of S bytes,
                   barrier before each timed call, N = 2, 3, 4 processes.
  * ring model   : 2(N-1)/N * S / B  (each rank sends and receives that many bytes).
Start method is spawn, like the rest of the lab.
"""
from __future__ import annotations

import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[2]
SIZES_MB = [1, 4, 16, 64]
WORLD_SIZES = [2, 3, 4]
REPEATS = 7


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank: int, world: int, port: int) -> None:
    os.environ.setdefault("USE_LIBUV", "0")      # Windows builds of torch ship TCPStore without libuv
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.set_num_threads(1)


def _pingpong(rank: int, world: int, port: int, out) -> None:
    _init(rank, world, port)
    t = torch.ones(SIZES_MB[-1] * 2**20 // 4)
    times = []
    for i in range(REPEATS + 2):
        dist.barrier()
        t0 = time.perf_counter()
        if rank == 0:
            dist.send(t, 1); dist.recv(t, 1)
        else:
            dist.recv(t, 0); dist.send(t, 0)
        if i >= 2:
            times.append(time.perf_counter() - t0)
    if rank == 0:
        one_way = statistics.median(times) / 2
        out.put({"bytes": t.numel() * 4, "one_way_s": one_way, "B_bytes_s": t.numel() * 4 / one_way})
    dist.destroy_process_group()


def _allreduce(rank: int, world: int, port: int, out) -> None:
    _init(rank, world, port)
    res = {}
    for mb in SIZES_MB:
        t = torch.ones(mb * 2**20 // 4)
        times = []
        for i in range(REPEATS + 2):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(t)
            if i >= 2:
                times.append(time.perf_counter() - t0)
        res[mb] = statistics.median(times)
        t.fill_(1.0)
    if rank == 0:
        out.put(res)
    dist.destroy_process_group()


def _launch(fn, world: int) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=fn, args=(r, world, port, q)) for r in range(world)]
    for p in procs:
        p.start()
    out = q.get(timeout=600)
    for p in procs:
        p.join()
    return out


def main() -> None:
    pp = _launch(_pingpong, 2)
    B = pp["B_bytes_s"]
    print(f"point-to-point B = {B / 1e9:.2f} GB/s  ({pp['bytes'] / 2**20:.0f} MiB one-way {pp['one_way_s'] * 1e3:.1f} ms)")
    rows = []
    for n in WORLD_SIZES:
        meas = _launch(_allreduce, n)
        for mb in SIZES_MB:
            S = mb * 2**20
            model = 2 * (n - 1) / n * S / B
            m = meas[mb]
            rows.append({"N": n, "size_MiB": mb, "measured_s": m, "ring_model_s": model, "ratio": m / model,
                         "algbw_GB_s": S / m / 1e9, "busbw_GB_s": 2 * (n - 1) / n * S / m / 1e9})
            print(f"N={n} S={mb:3d} MiB  measured {m * 1e3:8.2f} ms   ring {model * 1e3:8.2f} ms   "
                  f"ratio {m / model:5.2f}   busbw {rows[-1]['busbw_GB_s']:.2f} GB/s")
    sys.path.insert(0, str(ROOT))
    from lab.common import fingerprint, now, write_json
    write_json(ROOT / "results" / "bonus" / "allreduce_gloo.json",
               {"pingpong": pp, "rows": rows, "time": now(), "fingerprint": fingerprint(),
                "torch": torch.__version__, "repeats": REPEATS})


if __name__ == "__main__":
    main()
