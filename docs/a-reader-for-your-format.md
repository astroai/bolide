# A reader for your format

This page is for somebody who has files of some kind, and wants them in PyTorch, JAX or NumPy as quickly as the disk or
the server can give them. The crates of bolide have what any reader needs: files that stay open, threads, memory, arrays
for each of these libraries, and answers that never mix two versions of a file. You write what only you know: where the
numbers are.

[`examples/npy_reader`](../examples/npy_reader/src/lib.rs) is a complete one for the `.npy` files of NumPy, on a disk or
on a server. You need Rust 1.89 or later. In a copy of this repository:

    cd examples/npy_reader
    pip install .
    python try_it.py

```text
the same numbers: True
the same from a file that is open: True
whole versions of a file that changes: True
```

For the last line, another thread writes over the bytes of the file on Linux. Other systems do not tell that such a
write is under way, so a new file takes the place of the old one there.

To begin your own, copy this folder to a place outside of this repository, and replace `npy_reader` and `npy-reader` by
another name in both `.toml` files, in the last function of `src/lib.rs` and in `try_it.py`. Then replace what reads the
header. The rest of this page goes through it, and [the last part](#what-is-here-for-which-format) says what is here for
which format.

[`examples/netcdf_reader`](../examples/netcdf_reader/src/lib.rs) is a longer one, for netCDF classic files as climate
models and weather services have them. It has all that the first one lacks: boxes of large arrays, numbers with the
highest byte first, records, and a header that stays known. Its first version took 23 minutes to write, by somebody who
had only this page and the crates.

## 1. `Cargo.toml`

A module for Python is a `cdylib`, and stands on PyO3 and the crates of bolide:

```toml
[lib]
crate-type = ["cdylib"]
```

Outside of this repository, these come from a commit of it, and not from a path:

```toml
bolide-base = { git = "https://github.com/astroai/bolide", rev = "…", features = ["python"] }
```

A profile makes the module smaller and some loops quicker, but only that of the outermost `Cargo.toml` counts:

```toml
# [profile.release]
# lto = true
# codegen-units = 1
```

`pyproject.toml` has all that `pip install .` needs. With `abi3-py311`, one build works for every Python from 3.11 on.

## 2. Where the numbers are

`header_of` reads the first bytes, and says which type and shape the numbers have, and where they begin. Files come from
anywhere, so whatever is in them may lead to an error, but never to a panic, or to more memory than the file explains.
`file.read_range` looks at the size of the file before it asks for memory, and the next function does the same:

```rust
    let size = shape
        .iter()
        .try_fold(dtype.size() as u64, |size, &side| size.checked_mul(side as u64));
    let size = size.filter(|size| *size <= file.size() - start);
    let size = size.ok_or_else(|| damaged("it ends within its numbers"))?;
```

## 3. Read them with all threads

```rust
    let mut array = Array::for_bytes_at(start, dtype, &shape)?;
    let parts: Vec<_> = array.bytes_mut().chunks_mut(PART).enumerate().collect();
    let place = |number: usize| start + (number * PART) as u64;
    // Where every read is a wait, the next parts are on their way before somebody needs them.
    let ranges =
        |number: usize, each: &mut dyn FnMut(Range<u64>)| each(place(number)..place(number + 1).min(start + size));
    let soon = Soon::of_copies(file, parts.len(), size, &ranges);
    // The threads take one part after the other. No two of them write to the same bytes.
    pool::run_each(parts, pool::available(), |(number, part)| {
        soon.ask(number);
        file.read_at(part, place(number))
    })?;
```

`file` is a `Source`: a file on a disk, one on a server, or bytes in memory. A read from a disk takes microseconds, and
one from a server many milliseconds, so there, all has to be on its way at the same time. `Soon` finds out which of them
it is, and asks for the next parts only where that helps.

If your numbers are compressed, or in chunks, this is where the work is. `bolide-pack` unpacks DEFLATE and BZIP2,
`bolide-codecs` has zstd, Blosc and more of them, and `recent` keeps chunks that are wanted again. The type of an
`Array` is one of the 15 of `DType`, in the order of bytes of this machine. If your files have the other one, or if
somebody wants only a part of an array, go on with [the next step but two](#6-a-part-of-a-large-array).

## 4. One version of the file

Another program can write to the file at any moment. `check` leaves a note then, and `steady` does all of it again:

```rust
    steady(|| {
        // If somebody has read this file before, it is still open.
        let file = files::open(path)?;
        let made = numbers_of(&*file);
        // This comes last, and also after an error, because half of a new file looks like a damaged one.
        file.check()?;
        made
    })
```

Open the file inside of the closure, because the next try needs its new version. Mind the `?`: if `numbers_of(&*file)?`
returned at once, nobody would ask whether the file has changed, and the user would hear of a damaged file.

## 5. Take what people have, and hand it to Python

```rust
#[pyfunction]
#[pyo3(signature = (source, library=Library::NumPy))]
fn read(source: &Bound<'_, PyAny>, library: Library) -> PyResult<Py<PyAny>> {
    let py = source.py();
    let given = Given::of(source)?;
    // Other threads of Python run meanwhile, and Ctrl-C ends the wait for a server.
    let array = away(py, || match given {
        Given::Path(path) => load(&path).map_err(|error| error.at(path.display())),
        Given::Bytes(bytes) => numbers_of(&Bytes(bytes)),
        Given::Store(store, name) => FarFile::open(store)
            .and_then(|file| numbers_of(&file))
            .map_err(|error| error.at(name)),
    })?;
    Ok(array.into_python(py, library)?.unbind())
}
```

`Given::of` takes a path, an address such as `https://…` or `s3://…`, a file that is open in Python, or bytes. For
addresses, `fsspec` and what it needs for them have to be installed. If somebody replaces a file on S3 or on a web
server while you read it, that is an error, and on other servers nobody would notice. If you do not want any of this,
take a `PathBuf`, and leave out `bolide-far`.

`into_python` copies nothing. It gives the memory of the array to the library that `library` names. An `Error` becomes
the exception of Python that fits, such as `OSError` for `Error::File`.

If your function also has an argument `device`, make a `bolide_base::python::Goal` of both, ask its `check` before you
read, and let its `give` make the tensor. If one can write `file[100:200, 3]`, `python::index::Selection::of` says which
parts of the file that is.

```rust
#[pymodule(gil_used = true)]
fn npy_reader(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?; // once for each module
    module.add_function(wrap_pyfunction!(read, module)?)
}
```

`gil_used = true` has to be there: the functions for tensors rely on it.

## 6. A part of a large array

A box of an array is many short runs of numbers, with gaps between them. `bolide-gather` reads such runs, and decides
what is quickest for this file: one long read, many short ones, or none, if the system has the file in memory. You say
where the numbers are. This is from the example for netCDF, and works for any number of axes:

```rust
    let swapped = (size > 1 && cfg!(target_endian = "little")).then_some(size);
    let mut gather = Gather::new(origin, Encoding::Plain { size, swapped }, goal);
```

The file has the highest byte first, so each number of `size` bytes is turned around on its way. Then comes one number,
and after that the same again for each index of the last axis, of the one before it, and so on:

```rust
    let mut block = Block::run(variable.begin + first, 0, 0, 1);
```

```rust
        block.repeat(count, stride / size as u64, len);
        len *= count;
```

A `Repeat` says how many times, how far apart in the file, and how far apart in memory, both in numbers. The order of
the repeats makes no difference. Records are only one more axis, whose stride is the length of a record. If that is no
multiple of the size of a number, count in bytes, with `Encoding::Plain { size: 1, swapped: None }`, or add a block for
each record.

`origin` is an `Arc<dyn Origin>`. Bytes in memory are one, `Disk::from(file.clone())` makes one of a file from
`files::open`, and `Timed(file)` one of a `FarFile`.

For a long box, split it into parts of about a megabyte, and let several threads read:

```rust
    let ask = |i: usize| _ = gather(origin, variable, &strides, &parts[i], Goal::Ask);
    each_part(jobs, PART, pool::available(), ask, |(part, out)| {
        let goal = if is_past { Goal::Past(out) } else { Goal::Read(out) };
        gather(origin, variable, &strides, part, goal)
    })?;
```

The same function reads a part, or with `Goal::Ask`, only tells a slow disk or a server what comes next.

## 7. Test it

- Compare it with a slow and simple reader, on files with random numbers of each type.
- Damage files: cut them at each byte, and change some bytes. Each of them is an error or gives an answer, and none ends
  Python.
- Read a file that another thread changes all the time, as `try_it.py` does.
- Read in a child process that comes from a `fork`, as the workers of a `DataLoader` do. What is in a `static` needs
  `bolide_base::lock`, because a lock of the standard library can stay locked there for ever.

## What to decide

**What to keep.** `files::open` keeps the file open for the next call, together with what you have found out about it.
`file.known::<Facts>()` gives your own struct for this version of the file, for example with its header or with the
places of all chunks. It goes away when the file changes. The struct begins empty, so what is in it is a `Once`:

```rust
#[derive(Default)]
struct Facts(Once<Arc<Header>>);
```

```rust
            let known = file.known::<Facts>();
```

```rust
            let header = known.0.get_or_try_init(|| header_of(&*origin).map(Arc::new));
```

**Read or map.** `file.look()` shows the bytes of a file without a copy. It is quicker for many small parts, but these
bytes can change while you look at them.

**One module or several.** Crates that go into the same module have to name the same commit of bolide. Several modules
in one process do not disturb each other.

## What is here for which format

Formats of all fields are made of the same parts, and most of them are here:

| If your files have | use |
| --- | --- |
| numbers in a row, or in records | `Array`, `file.look()` and `bolide-gather`, which also turns around the order of bytes |
| chunks or tiles with DEFLATE, gzip or bzip2 | `bolide-pack`, which is made for many short streams |
| chunks with zstd, LZ4 as blocks or frames, LZF, Blosc, szip (CCSDS 121.0), zfp or JPEG-LS, or their checksums | `bolide-codecs` |
| numbers of any number of bits | `bolide_codecs::bits` |
| columns for tables, with missing values and texts | `bolide_base::arrow`, for pyarrow, Polars, DuckDB and pandas |
| a list of parts, or many small files on a server, to read or to write | `bolide-far` |
| something to write | `bolide_base::publish` for new files, and `bolide_base::changing` for changes inside of one |

Not here so far are LZW, LERC, JPEG and JPEG 2000, and lengths of runs with dictionaries as in Parquet, for which Arrow
has a quick reader already.

So a reader for another field is often only what looks at the headers. For example:

- **GeoTIFF**, for images of the earth from satellites and aircraft: tiles with DEFLATE or zstd are here, and so is the
  way to read a few of them from a server. The differences between neighbours, which many of these files keep instead of
  the numbers, are a short loop. Tiles with LZW or JPEG need a decoder.
- **GRIB2**, for weather models: fields that are packed with CCSDS, as those of ECMWF are, come out of
  `bolide_codecs::Szip`. Each is a whole number, to which the header gives a scale and an offset. Those that are packed
  as differences of groups of numbers, as in the HRRR of NOAA, take a loop on `bolide_codecs::bits`.
- **netCDF**, for climate and oceans: files of version 4 are HDF5, so torchhdf5 reads them. For the older kind, the
  example [`netcdf_reader`](../examples/netcdf_reader/src/lib.rs) is a reader.
- **Zarr**, for all of them in the cloud: `bolide-codecs` has its codecs, and `bolide-far` asks for many chunks at the
  same time. torchvisibility has a reader for versions 2 and 3.

[The crates](crates.md) says more about files, threads, memory and loops, with what we have measured. [The front page of
`bolide-base`](../crates/bolide-base/README.md) lists all of its parts, and torchhdf5 is a large reader on the same
crates.
