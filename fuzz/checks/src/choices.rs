//! Turns the bytes of a case into choices.

/// Choices that some bytes make, one after the other. When there are no more bytes, every choice is the first one.
pub struct Choices<'a>(&'a [u8]);

impl<'a> Choices<'a> {
    pub fn new(bytes: &'a [u8]) -> Choices<'a> {
        Choices(bytes)
    }

    pub fn byte(&mut self) -> u8 {
        self.0.split_off_first().copied().unwrap_or(0)
    }

    pub fn yes(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    /// Eight bytes as a number, the lowest one first.
    pub fn number(&mut self) -> u64 {
        u64::from_le_bytes([(); 8].map(|()| self.byte()))
    }

    /// From 0 up to `n`, without `n`. Small limits take one byte, others two or four, so that few bytes say much.
    pub fn below(&mut self, n: usize) -> usize {
        let number = match n {
            0..=0x100 => self.byte().into(),
            0x101..=0x1_0000 => usize::from(u16::from_le_bytes([self.byte(), self.byte()])),
            _ => u32::from_le_bytes([(); 4].map(|()| self.byte())) as usize,
        };
        number % n.max(1)
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// The next bytes, or as many as are left.
    pub fn bytes(&mut self, n: usize) -> &'a [u8] {
        let (bytes, rest) = self.0.split_at(n.min(self.0.len()));
        self.0 = rest;
        bytes
    }

    /// All bytes that are left.
    pub fn rest(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.0)
    }
}
