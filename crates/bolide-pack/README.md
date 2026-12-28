# bolide-pack

Packs and unpacks blocks of numbers with DEFLATE and BZIP2. Formats for measurements, such as FITS and HDF5, cut their
data into blocks of some KB up to some MB, and all bytes of a block are in memory. This crate is made for that: it needs
no time to get ready, and does not look for repeats that noise does not have. Any other program unpacks what it writes,
and it unpacks what any other program has written.

- `deflate`: DEFLATE, bare or inside of zlib or gzip. `unpack` is for one block, `Unpacker::unpack_each` for many, and
  `Parts` lets several threads unpack one long gzip stream. `Packer` packs, at one level.
- `bzip2`: the same for BZIP2, with an `Unpacker` and a `Packer`.
- `wide`: lets a loop of yours use the wide registers that only some processors have, and `pick` puts 16 bytes in any
  order with one instruction.

What it unpacks may come from anywhere. Damage gives an error, and nobody gets more bytes than they ask for.

## One block

```rust
use bolide_pack::deflate::{Packer, Trouble, Wrapper, unpack};

let numbers: Vec<u8> = (0..10_000u32).flat_map(|number| (number % 100).to_le_bytes()).collect();

let mut packer = Packer::default(); // keep it for the next block, because it keeps its memory
let mut room = vec![0; Packer::most(numbers.len())];
let size = packer.pack(&numbers, Wrapper::Zlib, &mut room).expect("this room is always enough");
let packed = &room[..size];
assert!(size < numbers.len() / 2);

let mut out = vec![0; numbers.len()];
assert_eq!(unpack(packed, Wrapper::Zlib, &mut out), Ok((size, numbers.len())));
assert_eq!(out, numbers);

// A format says how long a block is. If something else comes out, the file is damaged.
assert_eq!(unpack(packed, Wrapper::Zlib, &mut out[1..]), Err(Trouble::TooLong));
assert_eq!(unpack(&packed[..size / 2], Wrapper::Zlib, &mut out), Err(Trouble::Cut));
```

Check how many bytes came out, too: `unpack` is content with fewer than there is room for.

## Many blocks

One thread unpacks several streams in turns, which takes less time than one after the other. So give it all blocks that
it has to do. They come from a `Jobs`, and go back to it when they are done, in any order:

```rust
use bolide_pack::deflate::{Job, Jobs, Packer, Trouble, Unpacker, Wrapper};

/// The blocks that are left, each with its number and with room for its bytes, and what was wrong with others.
struct Blocks<'a> {
    left: Vec<(usize, &'a [u8], &'a mut [u8])>,
    damaged: Vec<usize>,
}

impl<'a> Jobs<'a> for Blocks<'a> {
    type Label = usize;

    fn next(&mut self) -> Option<Job<'a, usize>> {
        let (label, packed, out) = self.left.pop()?;
        Some(Job { packed, out, label })
    }

    fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
        if result.is_ok_and(|(_, size)| size == job.out.len()) {
            return;
        }
        self.damaged.push(job.label);
    }
}

let mut packed: Vec<Vec<u8>> = (0..8u8)
    .map(|number| {
        let mut room = vec![0; Packer::most(1000)];
        let size = Packer::default().pack(&[number; 1000], Wrapper::Gzip, &mut room);
        room[..size.unwrap()].to_vec()
    })
    .collect();
packed[5].truncate(12);

let mut out = vec![0; 8 * 1000];
let left = packed.iter().zip(out.chunks_mut(1000)).enumerate();
let left = left.map(|(number, (packed, out))| (number, &packed[..], out)).collect();
let mut blocks = Blocks { left, damaged: Vec::new() };
Unpacker::default().unpack_each(Wrapper::Gzip, &mut blocks);
assert_eq!(blocks.damaged, [5]);
assert_eq!(out[7000..], [7; 1000]);
```

The loops are a little quicker if `Job::out` has `SPARE` more bytes than come out of the stream. [The page about all
crates](../../docs/crates.md) says when that and `Parts` pay.

## A loop for wide registers

A program that is compiled for all x86-64 processors uses registers of 16 bytes. `with_wide_vectors` compiles a loop a
second time for AVX2, and `with_widest_vectors` a third time for AVX-512, and they choose when the program runs:

```rust
use bolide_pack::wide::{Work, with_widest_vectors};

struct Sum<'a>(&'a [u32]);

impl Work for Sum<'_> {
    type Result = u32;

    #[inline(always)] // Without this, the loop is compiled for the processors that everybody has.
    fn run(self) -> u32 {
        self.0.iter().fold(0, |sum, number| sum.wrapping_add(*number))
    }
}

assert_eq!(with_widest_vectors(Sum(&[1, 2, 3])), 6);
```
