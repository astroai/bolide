# The verdicts of the gate

Only `bolide gate` writes here. `ledger.jsonl` has one verdict per line, and each line holds the hash of the line
before. Next to it lie the sources of every engine that was judged, by their hash, the problems that engines failed at,
and what `bolide machine` measured. `docs/gate.md` in the branch `main` explains all of it.

    git worktree add ledger ledger     # in a copy of the branch `main`
    bolide ledger check
    bolide ledger show

bolide was called bolide at first. The engines had other names for the same things then, so all of them were judged
again. The 28 verdicts from before are in commit 0987a5a of this branch, and the last of them has the hash
`63a89fb102387468adc61c8e5749721956b6be11a9306c6df42fab52da125fc3`.
