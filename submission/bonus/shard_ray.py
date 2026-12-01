"""Bonus · stage 5 (shard 6,000 parcels over 4 workers) rewritten with Ray, vs lab/s2/distdata.py.

Run from the repo root:   python submission/bonus/shard_ray.py
Writes results/bonus/shard_ray.json.

Same work as the frozen multiprocessing runner: every worker sees all parcel ids, keeps the ones
where shard_of(shard_key(id), n) == rank (lab/s2/shard.py), and checksums each with
w2_checksum(len(id), blocks=1). Ray version: the id list is put once in the object store
(ray.put) and each rank is a @ray.remote task; ray.get gathers the results.
"""
from __future__ import annotations

import inspect
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(ROOT))

import ray  # noqa: E402

from lab.common import fingerprint, now, write_json  # noqa: E402
from lab.s2 import distdata  # noqa: E402

N, REPEATS = 4, 5


@ray.remote
def shard_task(rank: int, n: int, ids: list[str]):
    from lab.s2 import shard
    from lab.s2.workloads import w2_checksum
    t0 = time.perf_counter()
    mine = [p for p in ids if shard.shard_of(shard.shard_key(p), n) == rank]
    for p in mine:
        w2_checksum(len(p), blocks=1)
    return rank, mine, time.perf_counter() - t0


def run_ray(n: int) -> dict:
    ids = distdata.parcels()
    t0 = time.perf_counter()
    ref = ray.put(ids)                                   # one copy in the shared object store
    got = ray.get([shard_task.remote(r, n, ref) for r in range(n)])
    wall = time.perf_counter() - t0
    seen: dict[str, int] = {}
    for _, mine, _ in got:
        for p in mine:
            seen[p] = seen.get(p, 0) + 1
    counts = {r: len(m) for r, m, _ in got}
    return {"wall_s": wall, "missing": len(ids) - len(seen), "duplicates": sum(v > 1 for v in seen.values()),
            "imbalance": max(counts.values()) / (len(ids) / n), "per_worker": counts}


def _loc(*fns) -> int:
    return sum(1 for f in fns for line in inspect.getsource(f).splitlines() if line.strip())


def main() -> None:
    t0 = time.perf_counter()
    ray.init(num_cpus=N, include_dashboard=False, log_to_driver=False,
             _temp_dir=os.environ.get("RAY_TMP"),   # Windows: Ray needs a temp path without spaces
             runtime_env={"env_vars": {"PYTHONPATH": str(ROOT)}})
    init_s = time.perf_counter() - t0
    run_ray(N)                                           # warm-up: starts the worker processes
    ray_runs = [run_ray(N) for _ in range(REPEATS)]
    ray.shutdown()
    mp_runs = [distdata.run(N) for _ in range(REPEATS)]  # frozen runner: spawns 4 fresh processes each time
    out = {
        "n": N, "repeats": REPEATS, "ray_version": ray.__version__,
        "ray_init_s": init_s,
        "ray_wall_s_median": statistics.median(r["wall_s"] for r in ray_runs),
        "mp_wall_s_median": statistics.median(r["wall_s"] for r in mp_runs),
        "ray_last": ray_runs[-1], "mp_last": {k: mp_runs[-1][k] for k in ("missing", "duplicates", "imbalance", "per_worker", "wall_s")},
        "loc": {"ray_runner": _loc(shard_task._function, run_ray),
                "mp_runner_distdata": _loc(distdata._worker, distdata.run)},   # non-blank source lines
        "time": now(), "fingerprint": fingerprint(),
    }
    write_json(ROOT / "results" / "bonus" / "shard_ray.json", out)
    print(f"ray.init {init_s:.2f}s · Ray (warm workers) median {out['ray_wall_s_median']:.3f}s · "
          f"multiprocessing spawn median {out['mp_wall_s_median']:.3f}s")
    print("ray:", {k: out["ray_last"][k] for k in ("missing", "duplicates", "imbalance")},
          " mp:", {k: out["mp_last"][k] for k in ("missing", "duplicates", "imbalance")})


if __name__ == "__main__":
    main()
