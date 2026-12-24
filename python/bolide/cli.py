"""The `bolide` command. Exit codes: 0 for yes, 1 for no, 2 when there is no answer."""

import argparse
import importlib
import json
import sys
import traceback

UNITS = {"pixel": (1e9, "ns per pixel"), "cutout": (1e6, "us per cutout")}


def _parser():
    parser = argparse.ArgumentParser(prog="bolide", description="The shared core under torchfits and its siblings.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    gate = commands.add_parser("gate", help="judge an engine", description="Judge an engine, and keep the verdict.")
    gate.add_argument("folder", help="the folder with its engine.toml")
    gate.add_argument("--json", action="store_true", help="print the whole verdict as JSON")
    gate.add_argument("--seed", type=int, help="pose the problems of an old verdict again, and do not keep the new one")
    gate.set_defaults(run=_gate)

    ledger = commands.add_parser("ledger", help="look at old verdicts", description="Every verdict, in a chain.")
    actions = ledger.add_subparsers(dest="action", required=True, metavar="action")
    check = actions.add_parser("check", help="find changes in the past")
    check.add_argument("hash", nargs="?", help="the hash of a line that has to be there, as `check` printed it once")
    check.set_defaults(run=_check)
    show = actions.add_parser("show", help="print all verdicts in short, or one in full")
    show.add_argument("line", nargs="?", type=int, help="the number of the verdict")
    show.set_defaults(run=_show)
    replay = actions.add_parser("replay", help="judge all engines again after a change to the gate")
    replay.set_defaults(run=_replay)

    board = commands.add_parser("scoreboard", help="show how far the best engines are from the limit")
    board.set_defaults(run=_scoreboard)
    commands.add_parser("corpus", help="fetch and check the real files behind the probes", add_help=False)
    commands.add_parser("machine", help="measure this machine", add_help=False)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("corpus", "machine"):  # modules with a command line of their own
        return importlib.import_module(f"bolide.{argv[0]}").main(argv[1:])
    options = _parser().parse_args(argv)
    try:
        return options.run(options)
    except Exception as why:  # noqa: BLE001, a fault of the gate must not look like a verdict
        if not type(why).__module__.startswith("bolide."):
            traceback.print_exc()
        print(f"no answer: {why}", file=sys.stderr)
        return 2


def _gate(options):
    from bolide import gate, ledger  # they take a second to load, which the other commands do not need

    verdict = gate.judge(options.folder, options.seed)
    while options.seed is None:
        try:
            verdict = ledger.append(verdict)
            break
        except ledger.Outdated:
            verdict = gate.judge(options.folder)
    if options.json:
        print(json.dumps(verdict, indent=1))
    else:
        print(verdict["verdict"], *(f"- {note}" for note in verdict["notes"]), sep="\n")
        if verdict["problem"]:
            print(f"- the smallest problem that shows it: {ledger.folder() / verdict['problem']}")
    return int(not verdict["accepted"])


def _check(options):
    from bolide import ledger

    try:
        lines, last = ledger.check(options.hash)
    except ledger.Broken as why:
        print(f"broken: {why}")
        return 1
    print(f"ok: {lines} verdicts, and the last one has the hash {last}")
    return 0


def _show(options):
    from bolide import ledger

    entries = ledger.entries()
    if options.line is None:
        for entry in entries:
            print(f"{entry['n']:5} {entry['time']} {(entry['engine'] or {}).get('name', '?'):24} {entry['verdict']}")
        return 0
    if not 1 <= options.line <= len(entries):
        print(f"there are {len(entries)} verdicts", file=sys.stderr)
        return 2
    print(json.dumps(entries[options.line - 1], indent=1))
    return 0


def _replay(options):
    from bolide import gate, ledger

    differ = 0
    for old, new in ledger.replay(gate.judge, gate.this_machine()["name"]):
        is_same = old["accepted"] == new["accepted"]
        differ += not is_same
        print(f"{old['n']:5} {old['engine']['name']}: {'the same' if is_same else 'DIFFERS'}", flush=True)
        if not is_same:
            print(f"      before: {old['verdict']}\n      now:    {new['verdict']}", flush=True)
    return int(differ > 0)


def _scoreboard(options):
    from bolide import ledger

    print(f"{'score':>6} {'time':>22}  {'operation':15} {'engine':24} what")
    for row in ledger.scoreboard():
        times, unit = UNITS[row["unit"]]
        score = "?" if row["score"] is None else f"{row['score']:.2f}"
        what = f"{row['kind']} on {row['machine']}"
        print(f"{score:>6} {row['seconds'] * times:8.3g} {unit:13}  {row['operation']:15} {row['engine']:24} {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
