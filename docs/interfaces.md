# How the parts fit

```
include/bolide.h           the kernel contract
src/                       the Rust core: tile tables, codecs, cell index, planner, C API
src/encode/                the other direction: from pixels to the compressed tiles of CFITSIO
compat/                    headers, tables and new images as CFITSIO makes them, and its functions for comparing
crates/                    what torchfits 2.0 and readers of other formats stand on. crates.md is about them
python/bolide/
  _native.pyi              the compiled module that torchfits 2.0 calls. The rest of this page is about bolide.open
  __init__.py, core.py     open an image, read cutouts, save an index, explain a request
  batches.py               a problem with its answer, one class per operation
  corpus.py, corpus.toml   the real files: where they come from, their checksum, what each one tests
  probes.py                makes problems from real files, from synthetic files, and damaged ones
  sandbox.py               runs a program that can reach nothing but its inputs
  worker.py, harness.c     what runs inside the sandbox and calls the engine
  gate.py                  the rules: what an engine has to go through, and when it wins a race
  engines.py               reads the folder of an engine, and builds it
  sessions.py              a program that runs an engine in the sandbox, and answers questions
  problems.py              makes the questions of a race, and keeps problems that engines failed at
  ledger.py                keeps every verdict in a chain, and derives the registry and the scoreboard
  machine.py, machine.c    measures the machine: memory, storage, network, processor
  machine.x86_64           machine.c compiled, for machines without a compiler
  limits.py                the time that a perfect engine would need
  cli.py                   the `bolide` command
engines/<operation>/<name> engines, each with an engine.toml
build.rs                   compiles the fastest accepted engines into the core
planted/<name>             engines with a known bug, which the gate must reject
gpu/                       the same cells on a GPU
examples/                  programs to copy, for users
docs/make_reference.py     makes reference.md from the docstrings
benchmarks/times.py        times bolide and other readers in many situations, for the tables in these pages
benchmarks/versions.py     compares two versions of torchfits: images, cutouts, small files, tables, and writing
census/                    which codecs the public archives use
ledger/                    the verdicts, the engines they were about, the problems that failed, and machine profiles.
                           The branch `ledger` has those of this project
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

`{include}` is the folder of `bolide.h`, and `{out}` the library to write. `checked` builds the same code with a
memory checker, `-fsanitize=address`, and every kernel needs it.

A folder can hold several versions of one kernel, which differ in their compiler flags. Each has a `.toml` file of its
own, and `bolide gate engines/hcompress_boxes/planes/avx2.toml` judges that one. The name of the folder alone means
its `engine.toml`.

**What ships.** `build.rs` lists the accepted engines that are compiled into the library, with the flags of their
`build` command. `open` takes the fastest ones that the processor can run, and scalar ones where there are none.

A folder holds text files only, at most 1 MB in all. A reader imports its packages at the top of its module, because the
memory that they take is free only until the first `open`.

## Python interfaces

```python
import bolide

bolide.info(path)                                               # an Hdu for each: number, name, version, kind, shape,
                                                                # type and compression
image = bolide.open(path, hdu=None, index=None, cell_px=None, keep=True, readers=None, gap=None, header=None,
                    framework="torch")                          # a name, a file that is open, or the bytes of one
image.shape, image.tile                                         # one number per axis, the fastest axis last
image.dtype, image.stored                                       # the types of the values and of the stored numbers
image.hdu, image.compression                                    # its number, counted from 0, and "RICE_1", .. or None
image.header                                                    # as text, for astropy.io.fits.Header.fromstring and WCS
image.read(start=None, shape=None, dtype=None, raw=False, out=None, threads=None, fill=None)  # a box, or n for n starts
image.cutouts(corners, height, width, out=None, threads=None, dtype=None, fill=None)  # [n, ..., height, width]
bolide.cutouts(images, which, corners, height, width, out=None, threads=None, dtype=None, fill=None)  # of many images
bolide.keep_unpacked(bytes)                                     # the limit for unpacked pixels in this process, 256 MB
image.explain(corners, height, width)                           # dict: bytes, requests, cells, decoded_per_wanted
image.build_index(threads=None)                                 # complete the index now, not when it is needed
image.save_index(path)                                          # bolide.open(path, index=...) reads it back
image.use(operation, path, symbol)                              # take a function of another library as the kernel
image.close()                                                   # `with bolide.open(path) as image` does it too
bolide.core.built_in_kernels()                                  # "avx512", "avx2", "neon" or "scalar"

from bolide import probes                                       # every generator yields (label, batch)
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
verdict = gate.judge(engine, seed=None, limit=limit, against=None)  # a folder, a .toml, or verdict["engine"]
ledger.append(verdict)
ledger.best(operation, machine)                                 # the accepted engine that is fastest there
```

The same `rng` seed always gives the same problems. The gate draws a new seed for every verdict and writes it to the
ledger, so a verdict can be repeated but not foreseen.

A label says in words what is special about a problem. For a real file it starts with its name and HDU, as in
`PS1 HDU 1: ...`, because the gate times engines on copies of these files.

`open` reads the header and the table, and hardly anything else. Without a saved index, a tile is decoded from its start
until its second visit, and from then on the index has its states. [index-format.md](index-format.md) has the details
and the times.

`hdu` is a number, counted from 0, or a name, which is EXTNAME or HDUNAME in letters of any size, or a pair of a name
and its EXTVER, such as `("SCI", 2)`. As in CFITSIO, 0 stands for any version, and a header without EXTVER has 1. Blanks
at the end of a name do not matter, but those at its beginning do. If a header has one of these keywords twice, the first
one counts. The first image that fits counts, also when a table in front of it has the same name. Whenever another
program has changed the file, the name counts again. With a saved index, it only has to fit the HDU that the index is
about.

After `close`, only what describes the image is still there, and every use is a `ValueError`. A thread that is in a call
meanwhile ends it as if nothing had happened, and then the file closes.

Without `dtype`, `read` has the type that can hold every value, and `cutouts` have float32. Whole numbers of 32 or 64
bits do not all fit into that, and keep the type of `read`.

With `fill`, a number that the type can hold, boxes may reach over the edges of the image, be larger than it, or lie
beside it. This number stands where the image has no pixels.

Without `threads`, one thread computes. More of them are a positive whole number, and never more than there are cores.

**Tensors.** The core writes into memory that Python gives it, and knows nothing about tensors. `bolide.tensors` gets
this memory: from `torch.empty` and `numpy.empty`, and for any other library from the C library, as `Numbers`, which that
library then takes over with DLPack. It also finds the memory of tensors that come as `corners`, `out` or `path`. It
imports none of these libraries, and `framework` names the only one that is needed. The gate works with NumPy.

**Other libraries** call [`bolide_core.h`](../include/bolide_core.h), where one function, `bl_read`, does all of it: any
type, any boxes, values or stored numbers. `bl_read_filled` does it for boxes over the edges too. They can open an image
from a descriptor or from memory, and say where its header is. A library with threads of its own reads parts of an image
with one thread each. A request that starts threads has to wait for all of them, and on a busy machine that can take
some milliseconds. For everything but reading images, there is [`fitsio.h`](../compat/include/fitsio.h), whose library
has all functions of `bolide_core.h` too.

**How requests read.** A request reads the ranges that it needs, `readers` of them at the same time, and ranges closer
than `gap` bytes as one. When the caller gives no numbers, the last reads decide whether the file comes from the page
cache, from a disk in this machine, from another disk or from shared storage, and each of them has numbers of its own.
The page cache had it if the thread did not have to wait, which Linux tells. Elsewhere, and between the others, the
average time decides.

**A file on a disk** is read ahead. The request first tells the system all ranges that it needs next, up to 128 of
them. That takes a few microseconds, and the disk works on them at the same time while the request decodes what is
there. Ranges closer than 8 KB, or 32 KB on a slower disk, are one for the disk, but what lies between them is not
copied. Small ranges that follow each other come with one read.

**A file on shared storage** gets threads that only read, always the parts that come next, while the `threads` of the
request decode those that are there. So decoding costs the caller no more processors than it allows, and the storage
does not wait for it. When those who decode have nothing to do, the number of reads doubles. A disk gets such threads
too, when the process may use more cores than the request has threads. Whoever has read a part also has the system find
the pages for its pixels, because new memory often takes as long as a third of the decoding.

**When an image stays in memory.** bolide adds up what the reads of an image have cost. When this reaches the cost of
reading all of it, it is read once and kept, unless `keep` is false. So a visit never costs more than about twice as
much as the best plan. A first request for the whole image keeps nothing, because it is often the only one. An image in
the page cache is mapped instead of read, already at an eighth of that cost, and takes no memory of its own. When a
program makes such a file shorter meanwhile, the next request is an error, and the process goes on
([`bolide-map`](../crates/bolide-map/src/lib.rs)).

`bolide info FILE` prints what `bolide.info` says. The command line ends with 0 for yes, 1 for no, and 2 when there is
no answer.
