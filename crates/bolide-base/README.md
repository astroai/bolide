# bolide-base

What every reader of files needs, and nothing about any format of files:

Numbers and memory:

- `Array`: numbers of 15 types in aligned memory. PyTorch, JAX and NumPy take them over without a copy.
- `arrow::Column`: columns in the memory layout of Apache Arrow, for pyarrow, Polars, DuckDB and pandas.
- `python::View`: tensors of the caller, to read from and to write into, for example for `out=`. `View::fetch` also
  takes those on other devices, as a copy to read from.
- `Numbers`: numbers of somebody else that go into a file, wherever they are in memory.
- `index`: what somebody wants of each axis of an array, and `Selection`, which makes boxes of that. `python::index` has
  the way there from what stands in the brackets in Python: numbers, slices, an ellipsis, lists, tensors and masks.
- `memory`: what was freed waits some seconds for the next array, because the system takes long to clear new pages.
  `Buffer` is for bytes to read into, `keep` sets the limit, and `clear` gives everything back at once.
- `stores`: writes large results past the caches of the processor, and `pays` knows when that is worth it.
- `recent::Recent`: chunks or tiles that were unpacked last. All of them in a process share one limit.
- `rows::Rows`: the rows of some arrays in pieces, for threads that each take the next one.

Threads:

- `pool`: one pool of threads for the whole process. A child process that comes from `fork` gets its own.
- `lock`: what a child process can use, whatever other threads were doing during the `fork`. `Lock` is for facts that
  can be found out again, `Once` for what is found out once, and `Latest` for an `Arc` that somebody can replace. Those
  of the standard library would stop a child for ever, and so would `intern!` of PyO3: `bolide_base::intern!` does not.

Files:

- `File` and `file::Bytes`: bytes from a file or from memory behind one trait, `Source`. `File::look` shows a file
  without a copy. The `Version` of a file changes whenever somebody writes to it.
- `files`: the files that were used last stay open, together with what somebody has found out about them. After any
  change of a file, the next use gets its new version. Keep facts about a file with `file.known::<YourFacts>()`, and
  they go away with the version of the file that they describe. `files::open_with` also brings the first bytes, and
  tells a disk what else will be needed. A process that opens many files gets room for them early, before it has to
  wait.
- `slow`: for disks and networks that take a while to answer. `Soon` asks for what comes next while threads work,
  `Together` makes one question of ranges that are close to each other, and `wait_for_all` has many questions open at
  the same time. `map_each` and `run_each` share out work like those of `pool`, for example files, and more threads join
  in where these mostly wait. All of it begins only when reads turn out to be slow.
- `direct`: long reads and writes that go past the page cache, where a disk is quicker than that, or where the page
  cache could not keep the bytes. It measures the disk, and leaves the way to the page cache where that is better.
- `publish`: a new file gets its name once it is complete, and takes the place of an old one in one step.
- `changing`: changes inside of a file, one at a time also among several programs. The disk has room for all of it
  before the first byte changes, and on Linux, whoever opens the file meanwhile waits for the end.
- `steady`: does a piece of work again if another program has written to its files meanwhile, so that no result mixes
  two versions of a file. macOS does not tell while such a write over old bytes is under way.
- `lost`: files of which a disk or a server could not show a page to `File::look`. They are opened again, and read for a
  while, so that a short failure does no harm, and a longer one gives an error that names the byte.

On the way to somebody else:

- `between`: memory for a batch that goes to another process, and that comes back for the next one. Only on Linux.
- `python::Goal`: whose tensors somebody wants, and on which device, from the arguments `library=` and `device=`. Both
  PyTorch and JAX have devices. It says before a long read if there are no such numbers there: the GPU of a Mac has no
  float64, and JAX has no 64 bits unless somebody turns them on.
- `python::gpu`: numbers go to a GPU in pieces, through pinned memory that is used again and again.

And `Error`: what goes wrong. In Python each kind is the built-in exception that fits.

Codecs are in [`bolide-pack`](../bolide-pack/README.md) and [`bolide-codecs`](../bolide-codecs/README.md), many small
pieces of a file in [`bolide-gather`](../bolide-gather/README.md), and files on servers in
[`bolide-far`](../bolide-far/README.md).
[docs/crates.md](../../docs/crates.md) says when to use what, and what we have learnt on the way.

The feature `python` turns on everything that needs Python. A crate for a format has the same feature, and a function
that adds what it has to a module:

```rust
#[cfg(feature = "python")]
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?; // once for each extension module
    module.add_function(wrap_pyfunction!(read, module)?)
}

#[pyfunction]
#[pyo3(signature = (path, library=Library::PyTorch))]
fn read(py: Python<'_>, path: PathBuf, library: Library) -> PyResult<Py<PyAny>> {
    let array = py.detach(|| {
        let file = files::open(&path)?;
        let mut array = Array::new(DType::Int16, &[file.size() as usize / 2])?;
        let parts = array.bytes_mut().chunks_mut(1 << 20).enumerate().collect();
        pool::run_each(parts, pool::available(), |(i, part)| file.read_at(part, (i as u64) << 20))?;
        Ok::<_, Error>(array)
    })?;
    Ok(array.into_python(py, library)?.unbind())
}
```

The module itself has to say `#[pymodule(gil_used = true)]`. What `python` has for tensors looks at where their numbers
are, and uses them, while no other code of Python can run. Without the attribute, PyO3 tells a Python without the global
lock that the module needs none, and then another thread could change a tensor or free it in between.

`examples/handoff.rs` is a small module like that, and `tests/test_base.py` tries it with each library. It leaves out
that another program can write to the file meanwhile.
[A reader for your format](../../docs/a-reader-for-your-format.md) goes through a whole one step by step, and says what
`steady` does about that.
