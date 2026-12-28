//! Numbers in memory that other libraries can take over.

#[cfg(all(target_os = "linux", feature = "python"))]
use std::any::Any;
use std::hash::{Hash, Hasher};
use std::ptr::NonNull;
use std::sync::Arc;

pub use crate::memory::ALIGNED;
use crate::memory::Block;
use crate::{Error, Result, direct, pool};

/// A thread copies so many bytes at a time.
const PART: usize = 256 << 10;

/// The types of numbers that libraries have. All have all of them, except for `BFloat16`, which NumPy lacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// One byte, which is 0 or 1. Whoever fills an array has to keep that.
    Bool,
    /// An integer of 1 byte without a sign.
    UInt8,
    /// An integer of 1 byte.
    Int8,
    /// An integer of 2 bytes without a sign.
    UInt16,
    /// An integer of 2 bytes.
    Int16,
    /// An integer of 4 bytes without a sign.
    UInt32,
    /// An integer of 4 bytes.
    Int32,
    /// An integer of 8 bytes without a sign.
    UInt64,
    /// An integer of 8 bytes.
    Int64,
    /// A real number of 2 bytes, with 5 bits for the exponent.
    Float16,
    /// The first half of a `Float32`.
    BFloat16,
    /// A real number of 4 bytes.
    Float32,
    /// A real number of 8 bytes.
    Float64,
    /// Two `Float32`, the real part first.
    Complex64,
    /// Two `Float64`, the real part first.
    Complex128,
}

impl DType {
    /// All of them.
    pub const ALL: [DType; 15] = [
        DType::Bool,
        DType::UInt8,
        DType::Int8,
        DType::UInt16,
        DType::Int16,
        DType::UInt32,
        DType::Int32,
        DType::UInt64,
        DType::Int64,
        DType::Float16,
        DType::BFloat16,
        DType::Float32,
        DType::Float64,
        DType::Complex64,
        DType::Complex128,
    ];

    /// The name that PyTorch, JAX and NumPy have for it.
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::UInt8 => "uint8",
            DType::Int8 => "int8",
            DType::UInt16 => "uint16",
            DType::Int16 => "int16",
            DType::UInt32 => "uint32",
            DType::Int32 => "int32",
            DType::UInt64 => "uint64",
            DType::Int64 => "int64",
            DType::Float16 => "float16",
            DType::BFloat16 => "bfloat16",
            DType::Float32 => "float32",
            DType::Float64 => "float64",
            DType::Complex64 => "complex64",
            DType::Complex128 => "complex128",
        }
    }

    /// The type with this [name](DType::name).
    pub fn named(name: &str) -> Option<DType> {
        DType::ALL.into_iter().find(|dtype| dtype.name() == name)
    }

    /// Bytes for one number.
    pub fn size(self) -> usize {
        match self {
            DType::Bool | DType::UInt8 | DType::Int8 => 1,
            DType::UInt16 | DType::Int16 | DType::Float16 | DType::BFloat16 => 2,
            DType::UInt32 | DType::Int32 | DType::Float32 => 4,
            DType::UInt64 | DType::Int64 | DType::Float64 | DType::Complex64 => 8,
            DType::Complex128 => 16,
        }
    }

    /// Bytes of what is swapped when the order of bytes changes. That is half of a complex number.
    pub fn unit(self) -> usize {
        match self {
            DType::Complex64 | DType::Complex128 => self.size() / 2,
            _ => self.size(),
        }
    }
}

/// A type of Rust with the layout of a [`DType`]. There is none for floats of 16 bits.
///
/// # Safety
/// Any bytes have to be a valid value of it. Its alignment must not be more than [`DType::unit`] of the type, because
/// numbers of somebody else can begin at any multiple of that.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    /// The type that a library knows it by.
    const DTYPE: DType;
}

macro_rules! elements {
    ($($type:ty = $dtype:ident),*) => {
        // SAFETY: these are plain numbers, or pairs of them.
        $(unsafe impl Element for $type { const DTYPE: DType = DType::$dtype; })*
    };
}
elements!(
    u8 = UInt8,
    i8 = Int8,
    u16 = UInt16,
    i16 = Int16,
    u32 = UInt32,
    i32 = Int32,
    u64 = UInt64,
    i64 = Int64,
    f32 = Float32,
    f64 = Float64,
    [f32; 2] = Complex64,
    [f64; 2] = Complex128
);

/// Bytes as the numbers that they are, if these are whole and begin where the processor wants them to.
pub fn typed<T: Element>(bytes: &[u8]) -> Option<&[T]> {
    // SAFETY: any bytes are a valid value of such a type.
    let (before, numbers, after) = unsafe { bytes.align_to() };
    (before.is_empty() && after.is_empty()).then_some(numbers)
}

/// Bytes that somebody else has and that stay where they are, such as those of a mapped file.
pub type Shared = Arc<dyn AsRef<[u8]> + Send + Sync>;

enum Owner {
    Us(#[allow(dead_code)] Block),
    Other(#[allow(dead_code)] Shared),
    /// These are some of its bytes, and nobody else has the same ones.
    Whole(#[allow(dead_code)] Arc<Memory>),
    /// Another process has the bytes before or after us.
    #[cfg(all(target_os = "linux", feature = "python"))]
    Between(#[allow(dead_code)] Arc<dyn Any + Send + Sync>),
}

/// Bytes at one place, for as long as anybody has them.
pub(crate) struct Memory {
    start: NonNull<u8>,
    size: usize,
    #[allow(dead_code)]
    owner: Owner,
}

// SAFETY: a `Memory` owns its bytes, or shares the ownership of bytes that threads may share.
unsafe impl Send for Memory {}
// SAFETY: as above. Nobody writes through a shared `Memory`.
unsafe impl Sync for Memory {}

impl Memory {
    /// The bytes begin so many behind the place where a page does.
    fn new(size: usize, skip: usize) -> Result<Memory> {
        let no_room = || Error::Memory(format!("there is no room for {size} bytes"));
        let block = Block::new(size.checked_add(skip).ok_or_else(no_room)?)?;
        // SAFETY: the block has so many more bytes.
        let start = unsafe { block.start.add(skip) };
        // Whatever is there now counts as written, and stays as it is, because the system takes no page of a block that
        // somebody has. So a reader gets the memory as plain bytes, without the time that it would take to set them to
        // 0 first.
        // SAFETY: the empty code has access to the memory, and leaves it as it is.
        unsafe { std::arch::asm!("/* {0} */", in(reg) start.as_ptr(), options(nostack, preserves_flags)) };
        Ok(Memory {
            start,
            size,
            owner: Owner::Us(block),
        })
    }

    #[cfg(feature = "python")]
    pub(crate) fn start(&self) -> *mut u8 {
        self.start.as_ptr()
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: these bytes are ours, and they count as written.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.size) }
    }
}

/// Numbers in C order without gaps. PyTorch, JAX and NumPy can take them over without a copy.
pub struct Array {
    pub(crate) memory: Arc<Memory>,
    dtype: DType,
    shape: Vec<usize>,
    is_read_only: bool,
}

/// The type, the shape and all bytes, so this takes as long as to read them. [`crate::steady`] needs it.
impl Hash for Array {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.dtype, &self.shape).hash(state);
        state.write(self.bytes());
    }
}

impl Array {
    /// Room for so many numbers. The bytes in it can be anything until somebody has written all of them.
    pub fn new(dtype: DType, shape: &[usize]) -> Result<Array> {
        Array::for_bytes_at(0, dtype, shape)
    }

    /// The same for numbers that come from this place of a file. If there are many, and nothing speaks against it, a
    /// disk can write them straight to where they belong (see [`crate::direct`]).
    pub fn for_bytes_at(at: u64, dtype: DType, shape: &[usize]) -> Result<Array> {
        let size = bytes_for(dtype, shape)?;
        let is_long = size as u64 >= direct::LEAST && at.is_multiple_of(ALIGNED as u64);
        let skip = if is_long { at as usize % direct::PAGE } else { 0 };
        Ok(Array {
            memory: Arc::new(Memory::new(size, skip)?),
            dtype,
            shape: shape.to_vec(),
            is_read_only: false,
        })
    }

    /// An array of zeros. It takes longer than [`Array::new`], whose numbers can be anything until somebody writes
    /// them.
    pub fn zeros(dtype: DType, shape: &[usize]) -> Result<Array> {
        let mut array = Array::new(dtype, shape)?;
        array.bytes_mut().fill(0);
        Ok(array)
    }

    /// A copy of these numbers.
    pub fn of<T: Element>(numbers: &[T], shape: &[usize]) -> Result<Array> {
        let mut array = Array::new(T::DTYPE, shape)?;
        let out = array.numbers_mut();
        if out.len() != numbers.len() {
            let text = format!("{} numbers do not have the shape {shape:?}", numbers.len());
            return Err(Error::Argument(text));
        }
        out.copy_from_slice(numbers);
        Ok(array)
    }

    /// Numbers where they are, in the bytes of somebody else from `at` on. Nobody can write to them. If they do not
    /// begin at a multiple of [`ALIGNED`] bytes, JAX makes a copy, and if not at a multiple of their size, this fails.
    pub fn shared(bytes: Shared, at: usize, dtype: DType, shape: &[usize]) -> Result<Array> {
        let size = bytes_for(dtype, shape)?;
        let part = (*bytes).as_ref().get(at..).and_then(|rest| rest.get(..size));
        let part = part.ok_or_else(|| Error::Argument(format!("there are no {size} bytes from {at} on")))?;
        if part.as_ptr().addr() % dtype.unit() != 0 {
            return Err(Error::Argument(format!("{} cannot begin at byte {at}", dtype.name())));
        }
        let start = NonNull::from(part).cast();
        let owner = Owner::Other(bytes);
        Ok(Array {
            memory: Arc::new(Memory { start, size, owner }),
            dtype,
            shape: shape.to_vec(),
            is_read_only: true,
        })
    }

    /// Numbers in the memory of a block that goes from one process to another, from byte `at` on (see
    /// [`crate::between`]).
    ///
    /// # Safety
    /// The owner keeps the bytes, and nobody else in any process writes to those of this array meanwhile.
    #[cfg(all(target_os = "linux", feature = "python"))]
    pub(crate) unsafe fn between(
        owner: Arc<dyn Any + Send + Sync>,
        bytes: NonNull<[u8]>,
        at: usize,
        dtype: DType,
        shape: &[usize],
    ) -> Result<Array> {
        let size = bytes_for(dtype, shape)?;
        if at.checked_add(size).is_none_or(|end| end > bytes.len()) || !at.is_multiple_of(dtype.unit()) {
            let text = format!("{} of shape {shape:?} cannot begin at byte {at}", dtype.name());
            return Err(Error::Argument(text));
        }
        // SAFETY: there are so many bytes.
        let start = unsafe { bytes.cast().add(at) };
        let owner = Owner::Between(owner);
        Ok(Array {
            memory: Arc::new(Memory { start, size, owner }),
            dtype,
            shape: shape.to_vec(),
            is_read_only: false,
        })
    }

    /// The same numbers in memory of their own, which can be written to. Several threads copy them if there are many.
    pub fn copied(&self) -> Result<Array> {
        let mut copy = Array::new(self.dtype, &self.shape)?;
        let parts = copy
            .bytes_mut()
            .chunks_mut(PART)
            .zip(self.bytes().chunks(PART))
            .collect();
        pool::run_each(parts, pool::available(), |(out, from): (&mut [u8], &[u8])| {
            out.copy_from_slice(from);
            Ok::<_, Error>(())
        })?;
        Ok(copy)
    }

    /// The type of its numbers.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Its sides. The numbers along the last one lie side by side in memory.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Whether libraries should not let anybody write to it.
    pub fn is_read_only(&self) -> bool {
        self.is_read_only
    }

    /// From now on, libraries that know read-only arrays do not let anybody write to it.
    pub fn read_only(mut self) -> Array {
        self.is_read_only = true;
        self
    }

    /// The same numbers with another shape.
    pub fn with_shape(mut self, shape: &[usize]) -> Result<Array> {
        if bytes_for(self.dtype, shape)? != self.memory.size {
            return Err(Error::Argument(format!("{:?} does not become {shape:?}", self.shape)));
        }
        self.shape = shape.to_vec();
        Ok(self)
    }

    /// The first of its rows, for somebody who could not know before how many there are. The room for the others stays
    /// in memory for as long as these.
    ///
    /// # Panics
    /// If the array has fewer rows, or none because it has no axis, or if it belongs to somebody else already.
    pub fn first_rows(mut self, rows: usize) -> Array {
        let count = self.shape.first_mut().expect("an array with an axis has rows");
        assert!(rows <= *count, "there are {count} rows and not {rows}");
        let memory = Arc::get_mut(&mut self.memory).expect("nobody else has this array yet");
        memory.size = memory.size / (*count).max(1) * rows;
        *count = rows;
        self
    }

    /// The parts along the first axis as arrays of their own. To other libraries, each of them looks as if it had been
    /// made alone. All of them stay in memory until the last one goes.
    ///
    /// # Panics
    /// If the array has no axis.
    pub fn into_rows(self) -> Vec<Array> {
        // Somebody else can have the numbers already, for example a tensor of Python. Then nobody may write to the
        // rows.
        let is_read_only = self.is_read_only || !self.is_unshared();
        let (&count, shape) = self.shape.split_first().expect("an array with an axis has rows");
        let size = self.memory.size / count.max(1);
        let row = |i: usize| {
            // SAFETY: there are so many rows of this size.
            let start = unsafe { self.memory.start.add(i * size) };
            let owner = Owner::Whole(self.memory.clone());
            Array {
                memory: Arc::new(Memory { start, size, owner }),
                dtype: self.dtype,
                shape: shape.to_vec(),
                is_read_only,
            }
        };
        (0..count).map(row).collect()
    }

    /// The same bytes as numbers of another type of the same size, for example what was read as int16 and has got the
    /// bytes of uint16 meanwhile. It is an error if such a number cannot begin where the bytes do.
    pub fn with_dtype(mut self, dtype: DType) -> Result<Array> {
        let can_begin_here = self.memory.start.addr().get().is_multiple_of(dtype.unit());
        if self.dtype.size() != dtype.size() || !can_begin_here {
            let text = format!("{} does not become {}", self.dtype.name(), dtype.name());
            return Err(Error::Argument(text));
        }
        self.dtype = dtype;
        Ok(self)
    }

    /// The bytes of all numbers, in the order of this machine.
    pub fn bytes(&self) -> &[u8] {
        self.memory.bytes()
    }

    /// The bytes to write to.
    ///
    /// # Panics
    /// If the array belongs to somebody else already, or is read-only.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(!self.is_read_only, "this array is read-only");
        let memory = Arc::get_mut(&mut self.memory).expect("nobody else has this array yet");
        // SAFETY: nobody else has these bytes, and they count as written.
        unsafe { std::slice::from_raw_parts_mut(memory.start.as_ptr(), memory.size) }
    }

    /// # Panics
    /// If the array has numbers of another type.
    pub fn numbers<T: Element>(&self) -> &[T] {
        assert_eq!(self.dtype, T::DTYPE);
        let bytes = self.bytes();
        // SAFETY: any bytes are numbers of this type. Whoever makes an array or changes its type sees to the alignment.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size_of::<T>()) }
    }

    /// # Panics
    /// As [`Array::bytes_mut`], and if the array has numbers of another type.
    pub fn numbers_mut<T: Element>(&mut self) -> &mut [T] {
        assert_eq!(self.dtype, T::DTYPE);
        let bytes = self.bytes_mut();
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len() / size_of::<T>()) }
    }

    /// Whether nobody else has the memory.
    pub fn is_unshared(&self) -> bool {
        Arc::strong_count(&self.memory) == 1
    }
}

/// The bytes that such an array takes. A file can claim any shape.
pub fn bytes_for(dtype: DType, shape: &[usize]) -> Result<usize> {
    let size = shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    // An axis of length 0 makes any array empty, also when the others are too long.
    let size = if shape.contains(&0) { Some(0) } else { size };
    size.filter(|&size| isize::try_from(size).is_ok())
        .ok_or_else(|| Error::Memory(format!("there is no room for {} of shape {shape:?}", dtype.name())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_where_they_were_written() {
        let mut array = Array::new(DType::Int32, &[2, 3]).unwrap();
        array.numbers_mut::<i32>().copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(array.bytes().as_ptr().addr() % ALIGNED, 0);
        let array = array.with_shape(&[6]).unwrap().with_dtype(DType::UInt32).unwrap();
        assert_eq!(
            (array.numbers::<u32>(), array.shape()),
            (&[1, 2, 3, 4, 5, 6][..], &[6][..])
        );
        assert_eq!(
            Array::zeros(DType::Complex128, &[2]).unwrap().numbers::<[f64; 2]>(),
            [[0.0; 2]; 2]
        );
        assert_eq!(Array::of(&[1.5f32, 2.0], &[2]).unwrap().numbers::<f32>(), [1.5, 2.0]);
    }

    #[test]
    fn numbers_begin_where_the_processor_wants_them_to() {
        let bytes: Shared = Arc::new([1u32, 2, 3, 4].map(u32::to_ne_bytes).as_flattened().to_vec());
        // One of these two places is no multiple of 8, and a complex number of two times 4 bytes can begin at both.
        for at in [0, 4] {
            let pairs = Array::shared(bytes.clone(), at, DType::Complex64, &[1]).unwrap();
            let start = pairs.bytes().as_ptr().addr();
            let long = pairs.with_dtype(DType::Int64);
            assert_eq!(long.is_ok(), start.is_multiple_of(8));
            if let Ok(long) = long {
                assert_eq!(long.numbers::<i64>()[0].to_ne_bytes(), long.bytes());
            }
        }
    }

    #[test]
    fn the_first_rows_are_an_array() {
        let numbers: Vec<_> = (0..12i16).collect();
        let array = || Array::of(&numbers, &[4, 3]).unwrap();
        for rows in 0..=4 {
            let first = array().first_rows(rows);
            assert_eq!(
                (first.shape(), first.numbers::<i16>()),
                (&[rows, 3][..], &numbers[..rows * 3])
            );
        }
        assert_eq!(
            Array::zeros(DType::Int8, &[0, 3]).unwrap().first_rows(0).shape(),
            [0, 3]
        );
        assert!(std::panic::catch_unwind(|| array().first_rows(5)).is_err());
    }

    #[test]
    fn impossible_shapes_are_errors() {
        assert!(matches!(
            Array::new(DType::Float64, &[1 << 40, 1 << 40]),
            Err(Error::Memory(_))
        ));
        assert!(matches!(Array::new(DType::Float64, &[1 << 59]), Err(Error::Memory(_))));
        assert!(
            Array::new(DType::Float64, &[1 << 40, 1 << 40, 0])
                .unwrap()
                .bytes()
                .is_empty()
        );
        assert_eq!(Array::new(DType::Float64, &[]).unwrap().bytes().len(), 8);
        assert!(Array::of(&[1u8, 2], &[3]).is_err());
        assert!(Array::new(DType::UInt8, &[4]).unwrap().with_shape(&[5]).is_err());
        assert!(
            Array::new(DType::UInt8, &[4])
                .unwrap()
                .with_dtype(DType::Int16)
                .is_err()
        );
    }

    #[test]
    fn rows_are_arrays_of_their_own() {
        let array = Array::of(&[1i16, 2, 3, 4, 5, 6], &[3, 2]).unwrap();
        let place = array.bytes().as_ptr();
        let mut rows = array.into_rows();
        assert_eq!(rows.len(), 3);
        for (i, row) in rows.iter_mut().enumerate() {
            assert_eq!(
                (row.shape(), row.bytes().as_ptr()),
                (&[2][..], place.wrapping_add(4 * i))
            );
            row.numbers_mut::<i16>()[1] *= 10;
        }
        // The last one keeps the memory of all.
        let last = rows.pop().unwrap();
        assert_eq!(rows[0].numbers::<i16>(), [1, 20]);
        drop(rows);
        assert_eq!(last.numbers::<i16>(), [5, 60]);

        assert!(Array::new(DType::Int16, &[0, 4]).unwrap().into_rows().is_empty());
        let empty = Array::new(DType::Int16, &[2, 0]).unwrap().into_rows();
        assert_eq!(empty.iter().map(|row| row.bytes().len()).collect::<Vec<_>>(), [0, 0]);
        let numbers = Array::of(&[7u8, 8], &[2]).unwrap().into_rows();
        assert_eq!((numbers[1].shape(), numbers[1].bytes()), (&[][..], &[8][..]));
    }

    #[test]
    fn bytes_of_others_stay_where_they_are() {
        let bytes: Shared = Arc::new(Array::of(&[1i16, 2, 3, 4], &[4]).unwrap().bytes().to_vec());
        let place = (*bytes).as_ref().as_ptr();
        let array = Array::shared(bytes.clone(), 2, DType::Int16, &[3]).unwrap();
        assert_eq!(
            (array.numbers::<i16>(), array.bytes().as_ptr()),
            (&[2, 3, 4][..], place.wrapping_add(2))
        );
        assert!(array.is_read_only());
        assert!(Array::shared(bytes.clone(), 1, DType::Int16, &[1]).is_err());
        assert!(Array::shared(bytes.clone(), 2, DType::Int16, &[4]).is_err());
        assert!(Array::shared(bytes, 9, DType::UInt8, &[0]).is_err());
    }
}
