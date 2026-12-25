# How the parts fit

```
include/bolide.h         the kernel contract
src/                       the Rust core: tile tables, codecs, cell index, planner, C API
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
  machine.x86_64           machine.c compiled, for machines without a compiler
  limits.py                the time that a perfect engine would need
  cli.py                   the `bolide` command
engines/<operation>/<name> engines, each with an engine.toml
build.rs                   compiles the fastest accepted engines into the core
planted/<name>             engines with a known bug, which the gate must reject
gpu/                       the same cells on a GPU
census/                    which codecs the public archives use
ledger/                    the verdicts, the engines they were about, the problems that failed, and machine profiles
```

## Engines

An engine is a folder with an `engine.toml`:

```toml
name = "lockstep-avx512"
operation = "rice_cells"          # or hcompress_boxes, to_float32, image_cutouts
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

`{include}` is the folder of `bolide.h`, and `{out}` the library to write. `checked` builds the same code with a memory
checker, `-fsanitize=address`, and every kernel needs it.

A folder can hold several versions of one kernel, which differ in their compiler flags. Each has a `.toml` file of its
own, and `bolide gate engines/hcompress_boxes/planes/avx2.toml` judges that one. The name of the folder alone means
its `engine.toml`.

**What ships.** `build.rs` lists the accepted engines that are compiled into the library, with the flags of their `build`
command. `open` takes the fastest ones that the processor can run, and scalar ones where there are none.

A folder holds text files only, at most 1 MB in all. A reader imports its packages at the top of its module, because
the memory that they take is free only until the first `open`.

## Python interfaces

```python
import bolide

image = bolide.open(path, hdu=None, index=None, cell_px=None, keep=True, readers=1, gap=65536)
image.shape, image.tile, image.bytepix, image.block             # (height, width), (height, width), 1|2|4, 16|32
image.cutouts(corners, height, width, out=None, threads=1)      # float32 [n, height, width]
image.explain(corners, height, width)                           # dict: bytes, requests, cells, decoded_per_wanted
image.build_index(threads=1)                                    # complete the index now, not when it is needed
image.save_index(path)                                          # bolide.open(path, index=...) reads it back
image.use(operation, path, symbol)                              # take a function of another library as the kernel
bolide.core.built_in_kernels()                                # "avx512", "avx2", "neon" or "scalar"
image.cell_batch(tiles, cells)                                  # CellBatch of these cells, with their answers

from bolide import probes                                     # every generator yields (label, batch)
probes.rice_cells(rng, n)                                       # CellBatch: survey cells and synthetic ones
probes.hcompress_boxes(rng, n)                                  # BoxBatch: survey masks and synthetic tiles
probes.to_float32(rng, n)                                       # ScaleBatch
probes.image_cutouts(rng, n, folder=None)                       # CutoutBatch, answers from CFITSIO
probes.damaged_cells(rng, n)                                    # CellBatch without answers
probes.damaged_boxes(rng, n)                                    # BoxBatch without answers
probes.damaged_files(rng, n, folder)                            # CutoutBatch without answers
probes.ENOUGH[name]                                             # a draw of so many batches leaves no case out

from bolide import gate, ledger, limits, machine
profile = machine.measure(storage=None)                         # dict, which `bolide machine` saves in the ledger
limit = limits.of_problems(profile, ledger.registry())          # function of a kind and a batch, in seconds or None
verdict = gate.judge(folder, seed=None, limit=limit, against=None)  # builds, probes, damages, times, audits
ledger.append(verdict)
ledger.best(operation, machine)                                 # the accepted engine that is fastest there
```

The same `rng` seed always gives the same problems. The gate draws a new seed for every verdict and writes it to the
ledger, so a verdict can be repeated but not foreseen.

A label says in words what is special about a problem. For a real file it starts with its name and HDU, as in
`PS1 HDU 1: ...`, because the gate times engines on copies of these files.

`open` reads the header and the table, and nothing else. Without a saved index, a tile is decoded from its start until
its second visit, and from then on the index has its states. Requests read the ranges that they need, `readers` of them
at the same time, and ranges closer than `gap` bytes as one. When all these reads together would have cost as much as
reading the whole image, it is read once and stays in memory, unless `keep` is false. [index-format.md](index-format.md)
has the details and the times.

The command line ends with 0 for yes, 1 for no, and 2 when there is no answer.
