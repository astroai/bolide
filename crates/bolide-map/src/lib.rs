//! Files in memory without a copy, which give an error and no crash when another program cuts them off.
//!
//! A [`Map`] shows the bytes of a file where the system has them. For many small parts of a file, or a few columns of a
//! wide table, that takes a fraction of the time of reads. But whoever looks at a page that is not in the file any
//! more, or that a server or a disk fails to give, gets the signal SIGBUS, which ends the process.
//!
//! Here a handler for this signal puts empty pages in the place of the lost ones, marks the map, and lets the program
//! go on with zeros. After its work it asks [`Map::is_whole`], and throws away what it has made if not. Nothing jumps
//! out of the handler, so it is safe for all that happens to be on the stack.
//!
//! A file that ends within a page has zeros up to the end of that page, and nobody gets a signal. So the question is
//! also whether the file is as long as before.
//!
//! All other errors on the bus go to the handler that was there before, and else end the process as they always did.
//! Others can put their handler in front of this one. PyTorch does so in the workers of its `DataLoader`. So
//! [`Map::prepare`] looks whether ours is still the first one, once in some milliseconds. Two modules of a process can
//! each have a copy of this library, and then the two take turns in being the first one. Each gives the other one what
//! is not about its own maps, and what is about none of them still gets to the handler that was there before both.
//!
//! Windows has no such signal, and lets nobody shorten or replace a file of which somebody has a map. So there are no
//! maps there: [`Map::new`] always gives an error, and whoever wants the bytes reads them.
//!
//! ```
//! # #[cfg(unix)] {
//! use std::{fs::File, sync::Arc};
//!
//! use bolide_map::Map;
//!
//! let path = std::env::temp_dir().join(format!("map-{}", std::process::id()));
//! std::fs::write(&path, [1, 2, 3, 4])?;
//! let file = Arc::new(File::open(&path)?);
//! // SAFETY: nobody else writes to this file.
//! let map = unsafe { Map::new(file, 1..4) }?;
//! let sum: u8 = map.bytes().iter().sum();
//! assert!(map.is_whole()); // so all of these bytes were in the file
//! assert_eq!(sum, 9);
//! # std::fs::remove_file(path)?;
//! # }
//! # Ok::<_, std::io::Error>(())
//! ```
#![allow(unsafe_code)] // Both the map and the handler are about memory that Rust knows nothing about.

#[cfg(not(unix))]
mod none;
#[cfg(unix)]
mod signal;
#[cfg(unix)]
mod unix;

#[cfg(not(unix))]
pub use none::Map;
#[cfg(unix)]
pub use unix::Map;
