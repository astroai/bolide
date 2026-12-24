# How the parts fit

```
include/bolide.h         the kernel contract
src/                       the Rust core: tile tables, cell index, planner, C API
python/bolide/
  __init__.py, core.py     open an image, read cutouts, save an index, explain a request
  batches.py               a problem with its answer, one class per operation
  corpus.py, corpus.toml   the real files: where they come from, their checksum, what each one tests
  probes.py                makes problems from real files, from synthetic files, and damaged ones
  sandbox.py               runs a program that can reach nothing but its inputs
  worker.py, harness.c     what runs inside the sandbox and calls the engine
  gate.py                  poses the problems, measures the time, gives the verdict
  ledger.py                keeps every verdict in a chain, and derives the registry and the scoreboard
  machine.py, machine.c    measures the machine: memory, storage, network, processor
  limits.py                the time that a perfect engine would need
  cli.py                   the `bolide` command
engines/<operation>/<name> engines, each with an engine.toml
planted/<name>             engines with a known bug, which the gate must reject
gpu/                       the same cells on a GPU
census/                    which codecs the public archives use
ledger/ledger.jsonl        the verdicts
```

## Engines

An engine is a folder with an `engine.toml`:

```toml
name = "lockstep-avx512"
operation = "rice_cells"          # or to_float32, image_cutouts
about = "Decodes 32 cells at once in AVX-512 registers."
language = "c"
needs = ["avx512f", "avx512bw"]   # processor flags as Linux names them. The gate skips machines without them.

# kernels only
symbol = "rice_cells"             # the exported C function
build = "gcc -std=c17 -O3 -mavx512f -mavx512bw -ffp-contract=off -shared -fPIC -I{include} -o {out} kernel.c"
checked = "gcc -std=c17 -g -O1 -mavx512f -mavx512bw -fsanitize=address,undefined -shared -fPIC -I{include} -o {out} kernel.c"

# readers only
module = "engine.py"
packages = ["fitsio"]             # Python packages that the module imports
```

`{include}` is the folder of `bolide.h`, and `{out}` the library to write. `checked` is a second build with a memory
checker, for languages that have one.

## Python interfaces

```python
import bolide

image = bolide.open(path, hdu=None, index=None, cell_px=128)  # hdu None: the first compressed image
image.shape, image.tile, image.bytepix, image.block             # (height, width), (height, width), 1|2|4, 16|32
image.cutouts(corners, height, width, out=None, threads=1)      # float32 [n, height, width]
image.explain(corners, height, width)                           # dict: bytes, requests, cells, decoded per wanted pixel
image.save_index(path)                                          # bolide.open(path, index=...) reads it back
image.cell_batch(tiles, cells)                                  # CellBatch of these cells, with their answers

from bolide import probes                                     # every generator yields (label, batch)
probes.rice_cells(rng, n)                                       # CellBatch: survey cells and synthetic ones
probes.to_float32(rng, n)                                       # ScaleBatch
probes.image_cutouts(rng, n)                                    # CutoutBatch, answers from CFITSIO
probes.damaged_cells(rng, n)                                    # CellBatch without answers
probes.damaged_files(rng, n, folder)                            # CutoutBatch without answers

from bolide import gate, ledger, limits, machine
profile = machine.measure(storage=None)                         # dict, saved as JSON by the command line
verdict = gate.judge(folder, seed=None)                         # builds, probes, damages, times, audits
ledger.append(verdict)
ledger.best(operation, machine)                                 # the accepted engine that is fastest there
```

The same `rng` seed always gives the same problems. The gate draws a new seed for every verdict and writes it to the
ledger, so a verdict can be repeated but not foreseen.
