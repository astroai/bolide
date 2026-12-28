# The crates, and how to build a reader on them

bolide began as a reader of cutouts. It is also the foundation of three libraries, and what they share is in crates that
know nothing about astronomy. [A reader for your format](a-reader-for-your-format.md) builds a small one step by step,
and this page has what a large one needs to know.

| Crate | What it is for | Stands on |
| --- | --- | --- |
| [`bolide-map`](../crates/bolide-map/src/lib.rs) | files in memory without a copy, and an error instead of a crash when somebody cuts them off | |
| [`bolide-base`](../crates/bolide-base/README.md) | arrays for PyTorch, JAX and NumPy, open files, threads, memory, batches for other processes and GPUs, errors | `bolide-map` |
| [`bolide-pack`](../crates/bolide-pack/README.md) | DEFLATE and BZIP2 for blocks of numbers, and loops for wide registers | |
| [`bolide-codecs`](../crates/bolide-codecs/README.md) | the other codecs for chunks of arrays: zstd, LZ4, LZF, Blosc, szip, zfp, JPEG-LS, and sorted bytes and bits | `bolide-base`, `bolide-pack` |
| [`bolide`](interfaces.md), in `src/` | pixels of FITS images: which bytes to read, which cells to decode, and the encoders | all above |
| [`bolide-compat`](../compat/README.md), in `compat/` | what the header of a FITS file means, and how to write one. It follows CFITSIO to the bit | `bolide` |
| [`bolide-fits`](../crates/bolide-fits/src/lib.rs) | FITS files as a whole: headers, images, tables, checksums, writing and changing | all above |
| [`bolide-image`](../crates/bolide-image/src/lib.rs) | statistics, clips, stretches and colours of images in memory | `bolide-base`, `bolide-pack` |
| [`bolide-text`](../crates/bolide-text/src/lib.rs) | columns as CSV and as VOTables | `bolide-base` |
| `bolide-python` | the module `bolide._native`, which has the functions of the last three | all |

- **torchfits 2.0** is Python only, and calls `bolide._native`. That module is no interface for others: it changes with
  torchfits, and [`_native.pyi`](../python/bolide/_native.pyi) has its functions. `bolide.open` is for everybody.
- **torchhdf5** compiles `bolide-base` and `bolide-pack` into a module of its own, and **torchvisibility** `bolide-base`
  and the crates of torchhdf5. Neither needs the wheel of bolide.
- All of it works on Linux and macOS. The first four crates also do on Windows, where torchhdf5 needs them. There,
  files are read and never mapped, and none stays open, since nobody could replace a file that is open.

A crate is a dependency like any other. None is on crates.io yet, so name a commit:

```toml
bolide-base = { git = "https://github.com/astroai/bolide", rev = "…", features = ["python"] }
```

## Rules for the crate of a format

- It works without Python. With its feature `python` it has a function `register(module)`, which adds its functions to
  any module. The README of `bolide-base` shows one.
- Two modules in one process each have their own copy of `bolide-base`. That does no harm: arrays travel by DLPack, and
  each copy of `bolide-map` hands on the errors on the bus that are not about its own maps. But each has its own list of
  open files. And all crates of one module have to name the same commit of bolide, or their arrays are of different
  types.
- No C or C++ library for a format, except to compare with it in tests.
- What is in a file is untrusted. It may lead to an error, and never to a panic, a crash, an endless loop, a wrong
  number, or memory that the size of the file does not explain. Every reader has a test that damages files, and a target
  in [`fuzz`](../fuzz/README.md), where libFuzzer looks for bytes that break it.
- Numbers never change silently. JAX makes int32 of int64 without a word, unless `jax_enable_x64` is on, so
  `bolide-base` raises an error. A number that a column or an image cannot hold is an error that says where it is. Only
  digits behind the last one that fits go without a word, and the ends of texts that are too long for their column, as
  they do in CFITSIO.
- `unsafe` is an error, except in modules that say why they need it, and each block says why it is sound.

## Files

`files::open(path)` gives the version of the file that the path leads to now. If it is open already, that takes one
question to the system, and `file.known::<YourFacts>()` still has what somebody found out about it. Never ask about a
path before you open it: on shared storage every question is a round trip.

`files::open_with(path, first, start, more)` tells a disk at once which ranges come next. A header and the pixels behind
it then arrive together. What one file has told about its layout helps with the next one of its kind
([`guess.rs`](../crates/bolide-fits/src/guess.rs)). A training that takes one piece of each file gains most.

**Many open files.** Linux makes a process with several threads wait for 15 to 30 ms when it opens its 64th file, and
again for the 128th, 256th and 512th. That was half of the time of a loader with two processes and 2,000 small images.
So `files` makes room for 1,024 at once: with the first file if the process has only one thread, as in a new process of
a loader, and otherwise in the background from the eighth file on. The last 256 files stay open, but once there are that
many, a small one only stays until some others have come, unless somebody comes back to it: to sort out the oldest ones
takes longer than to open such a file again.

**Files stay open.** Until then the system does not unmount their file system, and it keeps the space of a file that
somebody has deleted. `files::forget(path)` and `files::clear()` close them, and in Python `_native.forget_file(path)`
and `_native.forget_all_files()`. `files::keep(0, None)`, or `_native.keep_files(0)`, lets none stay open. A file whose
name is gone, or leads to another file, is closed when somebody asks for that name, and those on a disk of this machine
also without that: with each use, but only once in some milliseconds, one of the open files is asked whether it has a
name left.

**A file stays open only if its times tell of every change.** A second change can have the same time as the first one if
it comes at once. So a file has to be left alone for three seconds first, and for a minute where the times may come from
the clock of another machine: NFS, Ceph, SMB, 9P, Lustre, and all file systems that `clock.rs` does not know. If the
clock of a server is behind by more than a minute, a change that follows another one within some milliseconds can go
unnoticed. Files on FAT and on FUSE never stay open.

**Read or map?** `file.look()` shows the file without a copy. That is quickest for many small parts, and for some
columns of a wide table. The first look at a page takes a quarter of a microsecond, and `look.bytes()` is plain memory
after that. The result is None where the system cannot do it, and at first also for a file on storage that is far away.
If a disk fails to give a page, there are zeros in its place, and `look.check()` is an error. `steady` then opens the
file again, and `file.look()` gives None for a second, so have a way with reads at hand. A read either brings the bytes,
or says at which byte the disk has failed, and what the system says about it.

**A disk** wants many requests at once. One thread that gives hints for what comes next, and decodes behind them, needs
no others. **A server** wants many requests at once as well, but large ones: put together what is less than 256 KB
apart. `slow` does both, and begins only once reads turn out to be slow. `slow::expect_very_slow()` turns it on for a
test.

**Many files.** Share them out with `slow::map_each` or `slow::run_each` instead of `pool`. Where threads wait for
longer than they work, up to 24 of them read at the same time, however few processors there are. A job with one
processor read 32 images of 20 MB from the shared storage of a cluster in 0.5 seconds like that, and one after the
other in 2 to 5. On a quick disk nothing changes.

**Past the page cache.** `direct` lets a disk write straight into the memory of the caller. It pays for what would not
stay in the page cache, and for disks that are quicker than the page cache is. `direct` measures that by itself, and
gives None where the ordinary way is better.

## Files that another program writes to

No answer may mix two versions of a file. `steady(|| ..)` runs the work again if a file has changed meanwhile, until
nothing changes, or until the same comes out often enough. After two seconds it is an error.

- Everything from the opening of the file to the last look at it belongs into the closure. The last thing that it does
  is `file.check()`, also after an error, because half of a new version often looks like a damaged file.
- `check()` is Ok after a change, too. It leaves a note for `steady`, and nobody else reads it. Outside of `steady`, ask
  `file.is_unchanged()` instead, or work in `steady::once`, which gives None after a change.
- Who fills memory of somebody else returns `steady::filled(out)`, so that two tries can be compared.
- `steady::watch(files, work)` is for files that stay open.
- Two changes can leave a file with the same version. Before Linux 6.13, and on many other file systems, the times of a
  file go on in steps of some milliseconds, and in some of whole seconds. Whoever reads the file only once has nothing
  to do with that. But whoever keeps something of it for the next request asks `file.is_fresh()`, and as long as that is
  true, opens the file again for each request. `steady::at_rest(file)` says the same about a file of the standard
  library.
- What threads of the pool notice counts for whoever waits for them. Threads that you start yourself tell nobody.
- The time of a file says when a write began, and not when it ended. So `File::open` waits for a write that is under
  way, if the file has changed in the last ten seconds.
- A change can take many writes, and between two of them the file is neither the old one nor the new one. For that, its
  times say nothing at all. So whoever changes a file says when that begins and when it ends, and `File::open` waits for
  the end. After ten seconds, that is an error. The next part is about those who write.
- Bytes of a mapped file can change between two looks. Turn them into numbers first, and check these.

Two kinds of writes do not always change the time of a file, and nobody can notice them: those to memory to which a
program has mapped the file, and `O_DIRECT` over old bytes. Say so wherever you promise whole versions.

## Files that you change

A value can be wrong, a disk can be full, and a program can be stopped at any moment. So a new file gets its name when
it is complete ([`publish.rs`](../crates/bolide-base/src/publish.rs)), and a change inside of a file has an order
([`edit.rs`](../crates/bolide-fits/src/writing/edit.rs)):

1. Look for everything that can be wrong with the new values, and with the file.
2. Take room on the disk for the whole new file, with `changing::take_room`.
3. Write what comes behind the old bytes, and hear whether there was room for it. Then write what takes the place of
   others, and last the header, which says what all of it means.

NFS, SMB, Lustre and FUSE can take bytes that they have no room for, and say so only when the file is closed. To drop a
`File` hides that. So `Changing::hand_over` asks for it in between, `Draft::publish` closes a new file before that gets
its name, and [`file::close`](../crates/bolide-base/src/file.rs) is for all others.

So the file has its old bytes and its old length after an error. The exception is a disk that breaks after the first old
byte has changed. Then the error says that the file is damaged, and where.

A program that is stopped does no harm while it adds rows behind the last ones of a file. Where old bytes have to move,
such as those of the rows behind a new one, it leaves a damaged file. Whoever cannot risk that makes the change in a
copy, which then takes the place of the file. The functions of `bolide._native` that change rows, columns and headers do
that with `atomic=True`. It is also the way for file systems that never write to the same place twice, such as Btrfs and
ZFS, where a full disk can refuse new bytes in the place of old ones. A file that takes the place of another one is for
the same people from its first moment ([`access.rs`](../crates/bolide-base/src/access.rs)): it has the owner, the group
and the permissions of the old one, as far as the system allows that, and on Linux its access list and the notes of
users (`user.*`) as well.

`changing::open` gives a file to one change at a time, also among several programs, until the `Changing` that it returns
is dropped. The others wait, and it is an error if that takes too long. They also wait for a new file that is not
complete, and for somebody who has locked all of the file for reasons of their own. Look at the file again once you have
it, because the one before may have changed it: also which HDU has a name, and where the file ends.

**Readers wait for the end** of a change as well, if they open a file that has changed just now, in any thread or
program. Only the thread that changes the file does not wait for itself. If the change has a part that takes long and
writes nothing, `rest()` says that the file is whole meanwhile, and `go_on()` comes before the next write. A stream of
rows does so between two of its blocks. A new file that has its name from the beginning, from `Draft::with_its_name`, is
not whole before `publish`.

Both are locks on bytes so far behind that no file has them. They stop nobody who does not ask, such as CFITSIO, and
they are gone when the program is, whatever has happened to that. One system call takes both, because on Ceph each of
them is a question to a server, which takes longer than a small change. Only Linux has such locks, and only its own file
systems and Ceph are asked for them. Elsewhere, `flock` keeps two changes apart, and whoever reads a file between two
writes can get a part of both versions, without an error. The same goes for programs that write without a lock. When
only rows or HDUs come behind the last ones, that is no more than a header with the new checksums and the old number of
rows. `atomic=True` helps in all of these cases.

**A small new file** needs none of that, and no hidden name either. `Draft::at_once` creates it under its name and gives
it all of its bytes with one call to the system. Whoever opens it finds nothing or all of it, and looks again for some
milliseconds as long as it is empty. On Ceph, this takes a third of the time. `Edit::create` keeps a new file in memory
until it is complete, or too long for that: 64 KB, or 1 MB where the disk is at the other end of a network.

**HDUs that come behind others** need a file that ends where its last HDU does. In one that is cut off, the first new
header would become the missing pixels, and behind anything else nobody would find it. `Edit::behind` refuses both.
`splice::assemble` does not look, because its pieces can be any bytes.

## Threads

`pool::run(n, threads, work)` hands out the numbers from 0 to `n` in rising order. There is one pool for the process,
and a call never gets more threads than there are cores that it may use now.

- An idle core of a large machine takes 100 to 200 µs to begin. Whoever has less work than that for each thread should
  use fewer of them.
- Threads that need new pages close to each other wait for the same lock of the system. `pool::far_apart` puts their
  parts in an order in which they do not.
- Let the thread that has allocated something free it. Others wait for its arena in the C library.
- Release the GIL for everything that takes longer than about a microsecond, and never wait for a lock while you hold
  it.

**After a `fork`** a child process has only the thread that has called it. Each `DataLoader` forks, often while other
threads read, and a child works at once, whatever these were doing. For that, everything that a child can meet has a
`Lock`, a `Once` or a `Latest` of [`lock`](../crates/bolide-base/src/lock.rs): what is in a static, and what belongs to
a file or to an object of Python. A `Mutex` or a `OnceLock` of the standard library that another thread had during the
`fork` stays locked in the child for ever, so they are only for what belongs to a single call. The same goes for
`intern!` and `PyOnceLock::get_or_init` of PyO3, because they let other threads run while they hold a lock. Clippy knows
about most of this, and `tests/test_forks.py` forks at random moments of the first call. What the system has to call at
each fork is registered with `at_load!` when the library is loaded, because the first use can come when a fork has begun
already.

## Memory

- The system clears every new page, and that costs as much as a copy. So freed memory waits for the next result: up to
  256 MB, and larger blocks for at most ten seconds. `Array::new` and `Buffer` use it. If the system has no more, all of
  it goes back before that is an error. A thread of the pool that has no work gives back what nobody has needed for ten
  seconds. A process that never had such a thread does that at the next call, or with `memory::trim()`.
- `stores::fill` writes a long result past the caches. Ask `stores::pays(out)` before anybody has written to it.
- `recent` keeps tiles and chunks that somebody has unpacked, up to 256 MB for the whole process. Keep something from
  the second use on, and not from the first, or a single pass over a large file drives out all that is useful.
- For the workers of a `DataLoader`, `between` has memory that goes to the main process with a batch and comes back.
- `python::gpu` brings numbers to a GPU through a few pinned blocks: the GPU fetches one while threads fill the next.

## Loops

- `with_widest_vectors(work)` of `bolide-pack` compiles a loop for AVX2 and for AVX-512, and takes what the processor
  has. A closure in such a loop loses the wide instructions when it goes through a generic function. Look at the machine
  code, or at the time.
- `deflate::Unpacker::unpack_each` unpacks three streams in turns, 1.2 times as fast as one after the other. So give it
  all chunks that one thread has. `deflate::Parts` unpacks one long stream with several threads.
- Masks often have the same tile many times in a row. Compare the packed bytes with those before, and unpack them once.

## Tests

[AGENTS.md](../AGENTS.md) says how to run them.

- Tests of a crate run at the same time in one process, and some look at things that all of it shares. In `bolide-base`,
  a test that makes large arrays takes `memory::tests::ALONE` first. `direct::forget()` puts a process into a known
  state.
- Compare a new reader with a slow and simple one on random files, for example random headers with random names. Three
  wrong versions of a quicker search in headers have passed all other tests and failed there.
- `tests/test_stories.py` changes a file in random steps, next to a model in memory. Let it run for longer when a writer
  has changed: `BOLIDE_STORIES=2000 pytest tests/test_stories.py`. An error ends with the few calls that lead to it.
- Ask for the same thing again and again, in any order and from several threads. What a library remembers from one call
  for the next is where the rare wrong answers were.
- The harness, [io-harness](https://github.com/astroai/io-harness), compares what users call with other libraries, on
  real public files, and also races them.
