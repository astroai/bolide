# bolide-far

Reads parts of files that are not on a disk of this machine: objects of S3 and other servers, what else `fsspec` knows,
and files that somebody has opened in Python. It knows nothing about any format.

A question to a server takes a round trip, maybe 50 milliseconds, and brings a megabyte nearly as quickly as a byte. But
hundreds of questions can be on their way at the same time. So a reader should say early what it needs, and wait for it
late. This crate does the rest:

- Parts of a file that lie less than 64 KB apart come with one question.
- What is on its way is there for everybody who wants the same, and nobody asks twice.
- An answer of another length than the question is an error. Some servers do not know parts of files and send the whole
  file, whose bytes at the same places are others.
- A server that is busy gets the same question again, up to three times.
- A piece of more than 8 MB comes in parts at the same time, because one connection brings only so many bytes in a
  second. From a server with 40 milliseconds for each round trip and 100 MB in a second, 512 MB take 1.3 seconds like
  that, and more than 5 with one question.
- What has gone wrong is no answer for the next one who asks.

## A file, or many

`FarFile` is one file. It has the trait `Source` of [`bolide-base`](../bolide-base/README.md), as a file on a disk has,
so a reader for these works without a change. `prepare` and `begin` ask for ranges and do not wait, and `read_at` waits
for them. What helps a slow disk, such as `slow::Soon`, helps here too. Up to 256 MB can be on their way or wait for
somebody to read them, and of what has been read, the last 64 MB stay. Most readers need the beginning of a file first:
`open_with` asks for up to 8 MB of it together with the size, and saves a round trip.

`Far` is for a folder with many files, or for a reader that wants to know when each part comes. `ask` takes a list of
what is `Wanted`, and `wait` gives the bytes of each, or None if there is no such file.

Who gets the bytes is a `Store`: a trait with functions to ask for parts, for the size of a file or of many, and for the
folders in a folder. The first page of the documentation of the crate has a small one.

## Many small files that are new

`put` of a `Far` writes whole files at the same time, such as chunks of an array, and returns before any has arrived.
There is a `Written` for each, and `wait` says whether the server has it. Who asks for such a file after that never gets
an answer about the one before it. Two files for one path are as quick as each other, so wait for the first one before
you `put` the second one. `delete` takes a list of files, and it is no error if one was not there.

There is nothing here for a file that is too long for the memory, or for a part of one.

## From Python

With the feature `python`, `Given::of` takes what somebody gives for a file:

| | |
| --- | --- |
| a path, or `file://` and a path | the path, for the short way to a file on a disk |
| `s3://…`, `https://…`, `memory://…`, `zip://…::…` and all others that `fsspec` knows | a `Store` |
| what `fsspec.open` and `get_mapper` return, a `UPath`, a store of Zarr | a `Store` |
| a file that is open for reading, such as `io.BytesIO` or a member of an archive, but no stream | a `Store` for one file |
| an object with a `size` and a function `read_many(ranges)` that returns the bytes of each pair of numbers | the same |
| `bytes`, a `memoryview`, and everything else with a buffer | the bytes, without a copy |

```rust,ignore
#[pyfunction]
fn head(source: &Bound<'_, PyAny>, count: usize) -> PyResult<Vec<u8>> {
    let given = Given::of(source)?;
    away(source.py(), || match given {
        Given::Path(path) => first(&*files::open(path)?, count),
        Given::Bytes(bytes) => first(&file::Bytes(bytes), count),
        Given::Store(store, name) => first(&FarFile::open(store)?, count).map_err(|error| error.at(name)),
    })
}

fn first(source: &dyn Source, count: usize) -> Result<Vec<u8>> {
    source.read_range(0..count as u64)
}
```

`away` lets other threads of Python run meanwhile, and makes a `KeyboardInterrupt` of Ctrl-C while somebody waits. After
that, the thread asks for nothing any more, also if a reader ignores that something went wrong ahead of time.
`fsspec` and what it needs for an address have to be installed for addresses only.

A child process that comes from a `fork`, such as a worker of a `DataLoader`, opens connections of its own, and leaves
those of its parent alone. What the parent has asked for, it asks for again. It can also read files that the parent has
opened in Python, if they are plain files on a disk or bytes in memory. Others, such as `gzip.open` gives, would read at
the places of their parent, so they give an error there. Somebody can close a plain file, and it can still be read.

## What it does not do

Such a file has no version that would tell whether somebody has changed it, so nobody would notice a mix of two. It has
to stay as it is for as long as somebody has it open.

`tests/test_far.py` and `tests/test_far_again.py` try all of this with a server that makes the mistakes that real ones
make.
