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
- A server that is busy gets the same question again, up to three times. If it says how long to wait, that is what this
  does, but for no more than 90 seconds at a time.
- Nobody mixes two versions of a file. S3 and most web servers say with each answer which version it is from. Once
  somebody has replaced a file that is open here, it is an error to read more of it, and whoever opens it again gets the
  new one. That takes no question of its own.
- Bytes come as they are in the file. Many web servers say of each `.gz` file that its content is packed, and libraries
  for HTTP would unpack it, or fail to unpack a part of it.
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

## Files that stay on a disk

Whoever reads the same files again and again, such as a training with many epochs or eight processes of one, needs them
from the server only once. With the environment variable `BOLIDE_CACHE`, every library that has this crate in it keeps
what it reads from S3 and web servers in that folder:

```sh
export BOLIDE_CACHE=/scratch/me/bolide  # a disk of this machine
export BOLIDE_CACHE_GB=200              # 50 if nobody says it
```

- Nobody gets old bytes. Whoever opens a file asks the server for its tag, and takes from the disk only what has the
  same one. For whole small files, that takes one question for each, and the server sends the bytes only if they are
  new. So this saves bytes and most round trips, but it does not work without the server.
- All processes of a machine can use the folder at the same time, and none waits for another one. If two of them want
  the same for the first time, both ask the server.
- Whatever happens to the disk, a part with other bytes than somebody has written there is not used. Each 64 KB have a
  checksum. If the disk is full, or the folder has more than it should, those files go that nobody has used for longest.
- Only its owner can read a folder that this has made. Nothing in it says the address of a file.
- A small read takes 20 to 50 µs, and a long one goes with 3 GB/s on one thread, if the system has the file in memory.

Files without a tag do not stay: those of the other file systems of `fsspec`, and of web servers that have none. In
Rust, `Cached` puts a `Cache` in front of any `Store` that says the edition of its files.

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

Only S3 and web servers are asked for the version of a file. Of other file systems of `fsspec`, and of files that are
open in Python, nobody would notice a mix of two versions. They have to stay as they are for as long as somebody has
them open.

`Far` does not compare the parts of a file, because it has many files and keeps nothing about them. `Asked::edition`
says which version a part is from, for whoever finds one part of a file with another one.

A file from a server that knows no parts, or does not say how long the file is, gives an error here. Somebody has to
get all of it first, and give its bytes or its path.

The files `tests/test_far*.py` try all of this with a server that makes the mistakes that real ones make.
