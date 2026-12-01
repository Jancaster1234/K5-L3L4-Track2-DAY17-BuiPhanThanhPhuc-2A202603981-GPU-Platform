"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """TODO (section 2, stage 6): scale on the work that is waiting, not on CPU.

    Things a good answer thinks about (no formula given on purpose):
      * how much work one worker clears per decision interval
      * workers that are still starting will help soon, but not now
      * a burst that lasts less than one cold start
      * scaling down too eagerly, then paying the cold start again
    """
    cap = max(obs.capacity, 1e-9)          # tasks/s one Ready worker clears
    dt = DECIDE_EVERY

    # 1. Arrival rate: what was served this second + how fast the queue grew since last time.
    prev_waiting = mem.get("waiting", obs.waiting)
    lam = max(0.0, obs.running + (obs.waiting - prev_waiting) / dt)
    mem["waiting"] = obs.waiting

    # 2. A worker asked for now is only useful cold_s from now, so size for the rate we expect
    #    THEN: extrapolate the recent upward trend (never extrapolate a fall: that is scale-down).
    hist = mem.setdefault("lam_hist", [])
    hist.append((obs.t, lam))
    hist[:] = [(t, v) for t, v in hist if obs.t - t <= 2 * dt]
    slope = 0.0
    if len(hist) >= 2:
        (t0, v0), (t1, v1) = hist[0], hist[-1]
        slope = max(0.0, (v1 - v0) / max(1e-9, t1 - t0))
    lam_ahead = lam + slope * obs.cold_s

    # 3. Steady-state workers at ~90 % utilisation + extra workers to drain the backlog
    #    within a horizon tied to the cold start (no point planning faster than workers arrive).
    target_util = 0.9
    drain_horizon = max(dt, 0.5 * obs.cold_s)
    want = math.ceil(lam_ahead / (cap * target_util) + obs.waiting / (cap * drain_horizon))

    # 4. Scale-down: `ready + starting` is what we already pay for (starting workers count,
    #    so they are not requested twice). Never shrink while tasks wait, and only shrink to
    #    the highest recommendation seen over one cold start, so a short dip does not make us
    #    pay the cold start again a few seconds later.
    current = obs.ready + obs.starting
    recs = mem.setdefault("recs", [])
    recs.append((obs.t, want))
    recs[:] = [(t, d) for t, d in recs if obs.t - t <= max(dt, obs.cold_s)]
    if want < current:
        if obs.waiting > 0:
            return current
        want = max(d for _, d in recs)
    return want


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
