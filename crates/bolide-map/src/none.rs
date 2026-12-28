//! A system without maps. The functions are those of the others, so that nobody has to ask which system it is.

use std::convert::Infallible;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::Arc;

/// A part of a file in memory. Nobody has one on this system.
pub struct Map(Infallible);

impl Map {
    /// Always an error. Read the file.
    ///
    /// # Safety
    ///
    /// There are no conditions here, but on other systems.
    pub unsafe fn new(_file: Arc<File>, _range: Range<u64>) -> io::Result<Map> {
        Err(io::ErrorKind::Unsupported.into())
    }

    /// Do this before each request but the first one.
    pub fn prepare(&self) {
        match self.0 {}
    }

    /// The bytes of the range.
    pub fn bytes(&self) -> &[u8] {
        match self.0 {}
    }

    /// Have the system show all pages with these bytes now.
    pub fn show(&self, _bytes: Range<usize>) -> bool {
        match self.0 {}
    }

    /// Whether everything that anybody saw was in the file.
    pub fn is_whole(&self) -> bool {
        match self.0 {}
    }

    /// Whether a page was gone when somebody looked at it.
    pub fn is_lost(&self) -> bool {
        match self.0 {}
    }
}
