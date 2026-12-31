# Where bolide goes

seb approved this design on 31 December 2026. The full text, with sizes and measurements, is [a document of its
own](https://claude.ai/artifact/1vbsVrFCLeMM1H8yGxu9fK). This page is what somebody who works on bolide has to know.

## Layers

| Layer | What belongs there | For whom |
| --- | --- | --- |
| bolide | files, servers, caches, memory, transfers, and decoding on the device or the CPU. It knows no format | |
| `bolide-<format>` | one file format, of astronomy or not. No PyTorch needed, no sky and no physics | ML engineers, developers, agents, many sciences |
| `torch<format>` | what exists because of PyTorch: datasets, gradients, compiled transforms, distributed tensors | who has that format and uses PyTorch |
| torchsky | what needs the sky, physics or scales of time, at any wavelength | astronomers |

The first line that fits decides. The packages for formats are `bolide-fits`, `-hdf5`, `-zarr`, `-asdf`, `-pulsar`,
`-visibility`, `-parquet` and `-hats`. All are in this repository, in `formats/` and not in `crates/`, so that the crates
of the core still name no format. Each has a wheel. The torch libraries keep their repositories, names and functions, and
stand on these packages.

## Decoding on the device

Today, bolide unpacks on the CPU and copies the result. That is not enough: part of an H100 decoded 78 to 95 billion
pixels per second, and cutouts of 64 x 64 pixels came at 2.1 billion per second and not at 0.65, which four cores can do.

So a format does not call decoders any more. It says which bytes it wants, and which steps make an array of them. bolide
decides for each step whether the CPU or the device does it.

1. The answer is the same as from the CPU, bit for bit, or the step stays on the CPU.
2. Without a device, everything works as before.
3. A step that several formats need is here. A step that one format has, such as a scale and an offset, is in the package
   for that format.
4. PyTorch and JAX get the result without another copy.

| Device | Unpacks by itself | Stays on the CPU |
| --- | --- | --- |
| NVIDIA | our kernels, and gzip, zstd, LZ4 and Snappy with nvCOMP | headers, and which bytes to read |
| AMD | our kernels | also gzip and zstd, until somebody finds a decoder |
| Mac | our kernels, in memory that it shares with the CPU | also gzip and zstd, and all that needs float64 |
| TPU | only the last steps, as XLA programs: the order of bytes, shuffles, numbers of few bits | all else |

## Order

1. The device core, in this repository.
2. The crates of torchzarr, torchhdf5, torchasdf, torchpulsar and torchvisibility move into `formats/`, with their history.
3. Files on servers: the disk cache, and then what torchfits 2.0 has of its own for that, 12,900 lines of Python.
4. `bolide-fits` from the crates of torchfits 2.0. It reads from any source, and torchfits 2.0 comes out on top of it. The
   small readers of FITS in torchasdf and torchpulsar go.
5. torchsky gets the maths of torchpulsar, torchvisibility and torchhats.
6. `bolide-parquet`, on the crate `parquet` of Apache, and a thin `bolide-hats`.
7. One loader for training here, and the PyTorch layers on it.

Publishing on PyPI or crates.io is up to seb, each time.

## Tried, and not worth another try

- **One bolide for all packages in a process.** Four copies read as quickly as one (2.3 GB/s on 4 cores). Only the memory
  that they keep adds up, so they need one common limit.
- **`object_store` in the place of fsspec.** 400 pieces of 64 KB from a web server took 5.9 s and not 1.1 s.
- **Our own decoder for Parquet.** The crate of Apache is 1.5 to 10 times as quick as pyarrow already.
