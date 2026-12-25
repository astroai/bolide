"""The time that a perfect engine would need, from a machine profile. docs/limits.md explains the model.

A limit is either a law, which no program can beat, or an estimate, which rests on the best engine or on the typical
speed of a disk. An engine that is faster than a law did not do the work. One that is faster than an estimate has to be
looked at, and then either it or the estimate is wrong.
"""

from dataclasses import dataclass

import numpy as np

PAGE = 4096


@dataclass
class Plan:
    """What a request needs. For a batch, add up the numbers of its cutouts."""

    wanted: int  # pixels that the caller gets
    decoded: int  # pixels in the cells that hold them
    bytes: int  # compressed bytes of those cells
    requests: int = 0  # ranges to read from storage, 0 when the file is in memory
    read: int = 0  # bytes in those ranges, with the gaps that are read through


@dataclass
class Limit:
    seconds: float
    kind: str  # "law" or "estimate"
    parts: dict  # seconds of each part. They overlap, so they do not add up to the whole.


def kernel(profile, pixels, compressed=0, proven=None):
    """The time of a kernel for so many pixels of 4 bytes, from so many compressed bytes or stored integers.

    A law: every byte is loaded once and every pixel is stored once, both from the first cache. Loads and stores have
    ports of their own, so the slower of the two counts. With `proven`, the pixels per second of the best engine in the
    ledger, the answer is an estimate instead: what has been done can be done.
    """
    cache = profile["memory"]["one_core"]["L1"]
    parts = {"load": compressed / cache["read"], "store": 4 * pixels / cache["write"]}
    if proven is None:
        return Limit(max(parts.values()), "law", parts)
    return Limit(pixels / proven, "estimate", {"proven": pixels / proven})


def cutouts(profile, plan, decode, convert, storage=None, cores=1):
    """An estimate for cutouts: the best proven kernels, with everything around them as fast as this machine can.

    decode and convert are the best rates that the ledger has proven, in pixels per second and core. They must have been
    measured with the output in the cache. A copy to main memory inside the rate would be counted twice, and the limit
    would come out too slow. storage is an entry of profile["storage"], for files that are not in memory.
    """
    memory = profile["memory"]["all_cores" if cores > 1 else "one_core"]["memory"]
    parts = {
        "decode": plan.decoded / decode / cores,
        "convert": plan.wanted / convert / cores,
        "memory": plan.bytes / memory["read"] + 4 * plan.wanted / memory["write"],
    }
    # A core computes one thing after the other. The memory delivers and takes away meanwhile.
    busy = max(parts["decode"] + parts["convert"], parts["memory"])
    if not plan.requests:
        return Limit(busy, "estimate", parts)
    first, parts["storage"] = reads(storage, plan.requests, plan.read)
    # Nothing can be decoded before the first range is there, and the last range is decoded after all others are there.
    return Limit(max(first + busy, parts["storage"] + busy / plan.requests), "estimate", parts)


def reads(storage, requests, total):
    """Seconds until the first of these reads is back, and until all are, with the best number of them in flight and in
    the best moment that the profile saw.
    """
    table = {}
    for row in storage["random_read"]:
        fastest = max(row["bytes_per_s_of_each_turn"])
        table.setdefault(row["size"], []).append((row["p50_us"] / 1e6, row["size"] / fastest))
    sizes = sorted(table)
    size = max(total / requests, PAGE)
    if size > sizes[-1]:  # a longer read is cut into pieces
        requests, size = requests * size / sizes[-1], sizes[-1]
    latency, each = (
        float(np.exp(np.interp(np.log(size), np.log(sizes), [np.log(min(row[k] for row in table[s])) for s in sizes])))
        for k in (0, 1)
    )
    return latency, max(latency, requests * each)
