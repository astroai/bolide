"""Every verdict of the gate, in a file that only grows.

ledger.jsonl has one JSON object per line. Each line holds the hash of the line before it, so whoever changes the past
has to change every line since, and the hash of the last line shows it. Next to it lie the sources of every engine that
was judged, by their hash, and the problems that engines failed at.
"""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

START = "0" * 64  # what the first line has in place of a hash


class Broken(Exception):
    """The ledger is not what the gate has written."""


class Outdated(Exception):
    """An engine cannot take the first place, because it has not raced against the engine that is there now."""


def folder(home=None):
    """Where the ledger lies: $BOLIDE_LEDGER, or the folder `ledger` of this repository."""
    return Path(home or os.environ.get("BOLIDE_LEDGER") or Path(__file__).resolve().parents[2] / "ledger")


def _hash(entry):
    """The hash of a line, over everything in it but the hash itself."""
    content = {name: value for name, value in entry.items() if name != "hash"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def append(verdict, home=None):
    """Add a verdict. Returns the line as it stands in the ledger.

    Raises Outdated when it promotes an engine, and another gate has promoted one since the contest.
    """
    place = folder(home)
    place.mkdir(parents=True, exist_ok=True)
    with open(place / "ledger.jsonl", "a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        found = _parsed(file)
        if verdict["promoted"]:
            best = _registry(found).get((verdict["engine"]["operation"], verdict["machine"]["name"]))
            if best and best["engine"]["source"] != (verdict["against"] or {}).get("source"):
                raise Outdated(f"{best['engine']['name']} has taken the first place in the meantime")
        last, now = found[-1:], time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry = {"n": last[0]["n"] + 1 if last else 1, "time": now, **json.loads(json.dumps(verdict))}
        entry["previous"] = last[0]["hash"] if last else START
        entry["hash"] = _hash(entry)
        size = file.seek(0, os.SEEK_END)
        try:
            file.write(json.dumps(entry) + "\n")
            file.flush()
            os.fsync(file.fileno())
        except OSError:  # half a line, for example on a full disk, would break the ledger for everybody
            os.ftruncate(file.fileno(), size)
            raise
    return entry


def entries(home=None):
    """All lines, from the oldest to the newest. Raises Broken when one of them has been changed."""
    try:
        with open(folder(home) / "ledger.jsonl") as file:
            return _parsed(file)
    except FileNotFoundError:
        return []


def _parsed(lines):
    found, previous = [], START
    for n, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
            is_whole = line.endswith("\n") and entry["hash"] == _hash(entry)
        except (ValueError, KeyError, TypeError):
            raise Broken(f"line {n} is not a verdict") from None
        if not is_whole:
            raise Broken(f"line {n} has been changed: its hash does not fit")
        if entry["n"] != n or entry["previous"] != previous:
            raise Broken(f"a line is missing before line {n}, or was added")
        found.append(entry)
        previous = entry["hash"]
    return found


def check(expected=None, home=None):
    """The number of lines and the hash of the last one. Raises Broken when the chain does not hold.

    The chain cannot show that lines were cut off at its end. For that, note the last hash somewhere else and pass it
    here as `expected`: it has to be the hash of some line.
    """
    found = entries(home)
    if expected and expected not in [entry["hash"] for entry in found]:
        raise Broken(f"no line has the hash {expected}, so lines were removed or changed")
    return len(found), found[-1]["hash"] if found else START


# ---- engines by their hash -------------------------------------------------------------------------------------------


def keep(sources, name, home=None):
    """Keep a copy of the sources of an engine."""
    place = source(name, home)
    if place.exists():
        return
    place.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=place.parent) as part:
        shutil.copytree(sources, Path(part) / "copy")
        try:
            os.rename(Path(part) / "copy", place)
        except OSError:
            if not place.exists():  # or another gate has kept it in the meantime
                raise


def keep_package(package, name, home=None):
    """Keep a copy of a package, which needs a folder around it, because it has a name."""
    with tempfile.TemporaryDirectory() as folder:
        if package.is_dir():
            shutil.copytree(package, Path(folder) / package.name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(package, Path(folder) / package.name)
        keep(folder, name, home)


def source(name, home=None):
    return folder(home) / "sources" / name


# ---- what follows from the verdicts ----------------------------------------------------------------------------------


def registry(home=None):
    """The best engine for each operation and machine: {(operation, machine): line}.

    It is the last one that was promoted there, unless the same engine was rejected later.
    """
    return _registry(entries(home))


def _registry(lines):
    promoted = {}
    for entry in lines:
        if not entry["engine"]:
            continue
        line = promoted.setdefault((entry["engine"]["operation"], entry["machine"]["name"]), [])
        if entry["promoted"]:
            line.append(entry)
        elif not entry["accepted"]:
            line[:] = [other for other in line if _identity(other["engine"]) != _identity(entry["engine"])]
    return {key: line[-1] for key, line in promoted.items() if line}


def _identity(engine):
    """An engine is its sources, with those packages that the ledger keeps because they have no version."""
    return engine["source"], [v for v in engine.get("packages", {}).values() if v.startswith("files ")]


def best(operation, machine, home=None):
    """The line of the best engine for an operation on the machine of this name, or None."""
    return registry(home).get((operation, machine))


def losers(operation, machine, home=None):
    """How many engines have raced against the best one and lost, since it was promoted."""
    first = (best(operation, machine, home) or {"n": 0})["n"]
    return sum(
        entry["n"] > first
        and entry["machine"]["name"] == machine
        and (entry["engine"] or {}).get("operation") == operation
        and "gain" in entry["steps"].get("speed", {})
        for entry in entries(home)
    )


def scoreboard(home=None):
    """How far the best engines are from the limit, as a list of rows. The widest gap comes first."""
    rows = []
    for (operation, machine), entry in registry(home).items():
        speed = entry["steps"]["speed"]
        for kind, of in speed["kinds"].items():
            score = of["limit"] / of["seconds"] if of["limit"] else None
            row = {"score": score, "operation": operation, "kind": kind, "engine": entry["engine"]["name"]}
            rows.append({**row, "seconds": of["seconds"], "unit": speed["unit"], "machine": machine})
    return sorted(rows, key=lambda row: (row["score"] is None, row["score"]))


def replay(judge, machine, home=None):
    """Judge every engine of this machine again, with the seed and the opponent that it had.

    Yields the old line, the new verdict, and how they differ, or None. The ledger stays as it is.
    """
    latest = {}
    for entry in entries(home):
        if entry["engine"] and entry["machine"]["name"] == machine:
            latest[entry["engine"]["source"]] = entry
    for name, entry in latest.items():
        against = source(entry["against"]["source"], home) if entry["against"] else ""
        verdict = judge(source(name, home), entry["seed"], against=against, home=home)
        yield entry, verdict, _difference(entry, verdict)


def _difference(old, new):
    """What a verdict says that the old one does not, in words. The gain differs when the ranges have nothing in common."""
    if new["engine"] and new["engine"]["source"] != old["engine"]["source"]:
        return "the sources in the ledger are not those that were judged"
    if new["accepted"] != old["accepted"]:
        return "it is accepted now" if new["accepted"] else "it is rejected now"
    before, now = ((verdict["steps"].get("speed", {}).get("gain") or (None,) * 3)[1:] for verdict in (old, new))
    if None not in (*before, *now) and (before[0] > now[1] or before[1] < now[0]):
        return "it is slower now" if before[0] > now[1] else "it is faster now"
    return None
