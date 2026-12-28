//! Numbers of somebody else, for whoever writes them to a file.

use crate::DType;

/// Numbers in memory, with or without gaps between them.
pub trait Numbers: Send + Sync {
    /// Their type.
    fn dtype(&self) -> DType;

    /// The sides of the array that they make, the one of neighbours last.
    fn shape(&self) -> &[usize];

    /// Whether the bytes of each number are in the order that this machine does not have.
    fn is_swapped(&self) -> bool {
        false
    }

    /// The bytes of `count` numbers from the one with the index `first` on, in C order. They are copied into `room` if
    /// there are gaps between them.
    fn part<'a>(&'a self, first: usize, count: usize, room: &'a mut Vec<u8>) -> &'a [u8];

    /// How many numbers there are.
    fn count(&self) -> usize {
        self.shape().iter().product()
    }
}

/// Numbers side by side, whose bytes are in the order of this machine.
#[derive(Clone, Copy, Debug)]
pub struct Plain<'a> {
    /// The bytes of all of them.
    pub bytes: &'a [u8],
    /// Their type.
    pub dtype: DType,
    /// The sides of the array that they make, the one of neighbours last.
    pub shape: &'a [usize],
}

impl Numbers for Plain<'_> {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        self.shape
    }

    fn part<'a>(&'a self, first: usize, count: usize, _: &'a mut Vec<u8>) -> &'a [u8] {
        let size = self.dtype.size();
        &self.bytes[first * size..][..count * size]
    }
}
