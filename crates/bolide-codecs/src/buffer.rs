//! Memory to use again and again.

use bolide_base::{Array, DType, Result};

/// Bytes that are there to be written. What is in them at first can be anything, so nobody waits for zeros, and an
/// error comes back if there is no room, for example because a damaged file asks for too much.
#[derive(Default)]
pub struct Buffer {
    memory: Option<Array>,
    len: usize,
}

impl Buffer {
    /// Changes its length, and gives its bytes. If it was shorter, they are not those of before.
    pub fn sized(&mut self, len: usize) -> Result<&mut [u8]> {
        if self.capacity() < len {
            self.memory = None;
            self.memory = Some(Array::new(DType::UInt8, &[len])?);
        }
        self.len = len;
        Ok(self
            .memory
            .as_mut()
            .map_or(&mut [], |memory| &mut memory.bytes_mut()[..len]))
    }

    /// What is in it now.
    pub fn bytes(&self) -> &[u8] {
        self.memory.as_ref().map_or(&[], |memory| &memory.bytes()[..self.len])
    }

    /// How many bytes fit without new memory.
    pub fn capacity(&self) -> usize {
        self.memory.as_ref().map_or(0, |memory| memory.bytes().len())
    }

    /// Gives the memory back if it is more than this.
    pub fn shrink(&mut self, most: usize) {
        if self.capacity() > most {
            *self = Buffer::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_stays_until_it_is_too_much() {
        let mut buffer = Buffer::default();
        assert_eq!((buffer.bytes(), buffer.capacity()), (&[][..], 0));
        buffer.sized(1000).unwrap().fill(7);
        let first = buffer.bytes().as_ptr();
        assert_eq!((buffer.bytes().len(), buffer.capacity()), (1000, 1000));
        // Shorter ones and the same length take no new memory, and the bytes are still there.
        assert_eq!(buffer.sized(10).unwrap(), [7; 10]);
        assert_eq!((buffer.bytes().len(), buffer.capacity()), (10, 1000));
        assert_eq!(buffer.sized(1000).unwrap(), [7; 1000]);
        assert_eq!(buffer.bytes().as_ptr(), first);
        buffer.shrink(1000);
        assert_eq!(buffer.capacity(), 1000);
        buffer.shrink(999);
        assert_eq!((buffer.bytes().len(), buffer.capacity()), (0, 0));
        assert_eq!(buffer.sized(1001).unwrap().len(), 1001);
    }
}
