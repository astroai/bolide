//! What must hold for bolide whatever bytes it gets. Every function in [`TARGETS`] takes any bytes, makes something odd
//! or damaged of them, and panics if bolide does not behave. `fuzz/README.md` says what to do with them.
//!
//! Two programs call them. `tests/replay.rs` goes through the files in `fuzz/corpus` and some thousand cases that it
//! makes from them, on any Rust. The targets of `cargo fuzz` in the folder above look for bytes that reach new lines.
#![deny(unsafe_code)]

mod blocks;
mod choices;
mod chunks;
#[allow(unsafe_code)]
pub mod limits;
mod parts;

pub use choices::Choices;

/// A check that takes any bytes.
pub type Target = fn(&[u8]);

/// All of them with their names, which are those of the folders in `fuzz/corpus` as well.
pub const TARGETS: &[(&str, Target)] = &[
    ("deflate", blocks::deflate),
    ("deflate_together", blocks::deflate_together),
    ("deflate_parts", blocks::deflate_parts),
    ("bzip2", blocks::bzip2),
    ("chunks", chunks::chunks),
    ("packed_chunks", chunks::packed_chunks),
    ("pieces", parts::pieces),
    ("parts", parts::parts),
];

/// Run one of [`TARGETS`] by its name.
pub fn run(name: &str, bytes: &[u8]) {
    let target = TARGETS.iter().find(|(known, _)| *known == name);
    let (_, target) = target.unwrap_or_else(|| panic!("there is no target {name}"));
    target(bytes);
}
