# The verdicts of the gate

Only `bolide gate` writes here. `ledger.jsonl` has one verdict per line, and each line holds the hash of the line
before. Next to it lie the sources of every engine that was judged, by their hash, the problems that engines failed at,
and what `bolide machine` measured. `docs/gate.md` in the branch `main` explains all of it.

    git worktree add ledger ledger     # in a copy of the branch `main`
    bolide ledger check
    bolide ledger show
