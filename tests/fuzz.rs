//! Damaged files and damaged indexes: errors or some pixels, but no panic, no endless loop and no huge allocation.
//!
//! `BOLIDE_FUZZ=1000000 cargo test --release --test fuzz` tries more cases than usual.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use std::{env, fs, process, thread};

use common::{Example, Random, same};
use bolide::Result;
use bolide::image::{Image, Options};

/// Counts the bytes in use, and the highest number so far.
struct Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MOST.fetch_max(USED.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(memory, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Names the case that caused a panic.
struct Case(u64);

impl Drop for Case {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("this was seed {}", self.0);
        }
    }
}

/// Read a few cutouts in any way that there is.
fn read(random: &mut Random, path: &Path, index: Option<&Path>) -> Result<Image> {
    let options = Options {
        hdu: random.pick(&[None, None, Some(1), Some(1), Some(0)]),
        index,
        cell_px: random.pick(&[32, 64, 128, 1 << 20, 48]),
        readers: random.pick(&[0, 0, 0, 1, 3]),
        gap: random.pick(&[0, 100, u64::MAX]),
    };
    let image = Image::open(path, &options)?;
    let grid = image.layout().grid;
    let (height, width) = (
        1 + random.below(grid.height.min(70)),
        1 + random.below(grid.width.min(70)),
    );
    let corner = |_| {
        [
            random.below(grid.height - height + 1) as i64,
            random.below(grid.width - width + 1) as i64,
        ]
    };
    let corners: Vec<[i64; 2]> = (0..5).map(corner).collect();
    let mut out = vec![0.0; corners.len() * height * width];
    image.explain(&corners, height, width)?;
    image.cutouts(&corners, height, width, random.pick(&[1, 1, 1, 3]), &mut out)?;
    Ok(image)
}

fn read_all(path: &Path) -> Vec<f32> {
    let options = Options {
        hdu: None,
        index: None,
        cell_px: 64,
        readers: 0,
        gap: 0,
    };
    let image = Image::open(path, &options).unwrap();
    let grid = image.layout().grid;
    let mut out = vec![0.0; grid.height * grid.width];
    image.cutouts(&[[0, 0]], grid.height, grid.width, 1, &mut out).unwrap();
    out
}

fn damage(random: &mut Random, file: &mut Vec<u8>) {
    let numbers = [
        "0",
        "-1",
        "1",
        "2",
        "3",
        "16",
        "97",
        "4294967295",
        "4294967296",
        "9223372036854775807",
        "1E300",
        "T",
        "'",
        "",
    ];
    for _ in 0..1 + random.below(3) {
        let at = random.below(file.len());
        match random.below(8) {
            0 => file[at] = random.next() as u8,
            1 => file[at] ^= 1 << random.below(8),
            // A card of the header gets another value.
            2..=4 => {
                let card = random.below(file.len().min(5760) / 80) * 80;
                let value = format!("{:70}", random.pick(&numbers));
                file[card + 10..card + 80].copy_from_slice(value.as_bytes());
            }
            // Something else in the table, which starts after two blocks of header.
            5 | 6 => {
                let at = (5760 + 4 * random.below(100)).min(file.len() - 4);
                let number = random
                    .pick(&[0, 1, 1 << 31, u32::MAX, file.len() as u32])
                    .wrapping_add(random.below(20) as u32);
                file[at..at + 4].copy_from_slice(&number.to_be_bytes());
            }
            _ => file.truncate(at.max(5764)),
        }
    }
}

#[test]
fn damage_is_survived() {
    let cases = env::var("BOLIDE_FUZZ").map_or(5_000, |text| text.parse().unwrap());
    let name = |kind: &str| env::temp_dir().join(format!("bolide-fuzz-{}.{kind}", process::id()));
    let (path, index): (PathBuf, PathBuf) = (name("fits"), name("index"));
    let mut opened = 0;
    let mut example = Example::new(&mut Random(0));
    for seed in 0..cases {
        let _case = Case(seed);
        let random = &mut Random(seed);
        if seed % 20 == 0 {
            example = Example::new(random);
            fs::write(&path, &example.file).unwrap();
            assert!(same(&read_all(&path), &example.values), "seed {seed}");
        }
        let mut file = example.file.clone();
        damage(random, &mut file);
        fs::write(&path, &file).unwrap();

        let (used, start) = (USED.load(Relaxed), Instant::now());
        MOST.store(used, Relaxed);
        if let Ok(image) = read(random, &path, None) {
            opened += 1;
            image.save_index(&index).unwrap();
            damaged_index(random, &path, &index);
        }
        let most = MOST.load(Relaxed) - used;
        assert!(
            most < (32 << 20) + 100 * file.len(),
            "seed {seed}: {most} bytes for a file of {}",
            file.len()
        );
        assert!(start.elapsed() < Duration::from_secs(10), "seed {seed}");
    }
    assert!(
        opened > cases / 10 && opened < cases * 9 / 10,
        "{opened} of {cases} damaged files could be read"
    );
    fs::remove_file(path).unwrap();
    fs::remove_file(index).unwrap();
}

fn damaged_index(random: &mut Random, path: &Path, index: &Path) {
    let mut bytes = fs::read(index).unwrap();
    let (at, bit) = (random.below(bytes.len()), 1 << random.below(8));
    if random.below(4) == 0 {
        bytes.truncate(at)
    } else {
        bytes[at] ^= bit
    }
    fs::write(index, &bytes).unwrap();
    assert!(read(random, path, Some(index)).is_err());
    // With a new checksum, the damage reaches the code behind it.
    if let Some((body, sum)) = bytes.split_last_chunk_mut::<8>() {
        let hash = |hash: u64, &byte: &u8| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        *sum = body.iter().fold(0xcbf2_9ce4_8422_2325, hash).to_le_bytes();
        fs::write(index, &bytes).unwrap();
        let _ = read(random, path, Some(index));
    }
}
