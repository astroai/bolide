# bolide-gather

Reads many small pieces of a file into one piece of memory: the chunks of an array that a box touches, some columns of a
table, every tenth row. It knows nothing about any format. Whoever does says where the values are, and this crate
decides how to read them:

- Pieces that lie less than 16 KB apart come with one read, and what is between them is thrown away.
- Long pieces go straight to their place in the result.
- A slow disk hears of all pieces before the first one is needed, with as few questions as make sense.
- If the system has the file in memory and can show it, nothing is read into other memory first, once there is enough to
  read. It takes 4 to 7 µs to be shown 64 KB of a file, and a short read 0.4. So a file that was just opened is read,
  unless many pieces lie close together. For one that stays open, being shown pays sooner or later, and then a piece
  takes a third of the time.
- A long request on a quick disk can go past the page cache, if you ask for that with `past_the_cache`.

A `Block` says where values are: so many in a row, from a place in the file to a place in memory, and how that repeats.
Every axis of an array adds a `Repeat`, so a box in an array of any shape is one block, and the order of the axes makes
no difference. `Encoding` says how a value is written: as so many bytes, maybe in the other order, or as a bit. Places
are counted in values. If the rows of a table are no whole number of them long, count in bytes, as here:

```rust
use std::sync::Arc;

use bolide_base::{Array, DType};
use bolide_gather::{Block, Disk, Encoding, Gather, Goal, Origin};

# let path = std::env::temp_dir().join(format!("gather-readme-{}", std::process::id()));
// A table with 1000 rows of 12 bytes. Bytes 4 to 8 of each row are a number.
let table: Vec<u8> = (0..1000u32).flat_map(|row| [[0; 4], row.to_le_bytes(), [9; 4]].concat()).collect();
std::fs::write(&path, table).unwrap();

let file: Arc<dyn Origin> = Arc::new(Disk::open(&path)?);
let mut column = Array::new(DType::UInt32, &[1000])?;
// Four bytes in a row, a thousand times, 12 bytes apart in the file and 4 in memory.
let mut block = Block::run(4, 0, 0, 4);
block.repeat(1000, 12, 4);
let mut gather = Gather::new(&file, Encoding::Plain { size: 1, swapped: None }, Goal::Read(column.bytes_mut()));
gather.add(block)?;
gather.finish()?;
# if cfg!(target_endian = "little") {
assert!(column.numbers::<u32>().iter().copied().eq(0..1000));
# }
# std::fs::remove_file(path).unwrap();
# Ok::<_, bolide_base::Error>(())
```

- `Gather` takes blocks and reads them. What is in them can come from a damaged file: places that no file has are an
  error.
- `Goal` says what for: to read, to read past the caches of the processor, to ask a slow disk only, or to make a `Plan`.
- `past_the_cache` reads such plans past the page cache, if that is the best way.
- `each_part` reads parts on several threads, and asks for the next ones ahead of time, with a function that adds the
  same blocks for `Goal::Ask`. The example [`netcdf_reader`](../../examples/netcdf_reader/src/lib.rs) does that for
  boxes of large arrays.
- `Origin` is a source of bytes that can have a way past the page cache, and `Disk` is one for a file. `Kept` keeps it
  open, and does the work again if another program writes to the file meanwhile.
- `scatter`, `repeat`, `swap` and `unpack_bits` are the loops, for whoever has the bytes already.
