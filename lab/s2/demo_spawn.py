"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

Why it broke: with `spawn` every child starts a fresh interpreter and re-imports this
module to find `square`. The pool creation used to sit at module level, so each child
tried to start its own pool while still bootstrapping -> RuntimeError. Everything with a
side effect now lives under the `__main__` guard; children only see the definitions.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main() -> None:
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
