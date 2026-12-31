# Documents

| You want to | Read |
| --- | --- |
| bring files of a format to PyTorch, JAX and NumPy | [A reader for your format](a-reader-for-your-format.md) |
| build a large reader, and know what we have learnt about files, threads and memory | [The crates](crates.md) |
| look something up | the front page of each crate, and `cargo doc --open --no-deps` |
| know where bolide goes, and what comes next | [Where bolide goes](design.md) |
| make bolide better | [AGENTS.md](../AGENTS.md), and [what must hold whatever the bytes are](../fuzz/README.md) |

[`examples/npy_reader`](../examples/npy_reader/src/lib.rs) is a whole reader to copy, and
[`examples/netcdf_reader`](../examples/netcdf_reader/src/lib.rs) a longer one, for a format of climate and weather.
