"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.

Fixed:
  1. Correctness: built-in hash() of a str is salted per process (PYTHONHASHSEED), so each
     spawned worker computed a different shard for the same parcel -> duplicates + missing.
     Use a deterministic hash (CRC32) that is identical in every process and on every OS.
  2. Balance: keying on the depot sent every HCM parcel (~45 % of traffic) to one worker.
     Key on the whole parcel id, which is unique, so the hash spreads parcels evenly.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    return parcel_id


def shard_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % n
