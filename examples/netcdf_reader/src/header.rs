//! What the header of a netCDF classic file says: CDF-1, CDF-2 and CDF-5, which differ in how long their numbers are.

use bolide_base::{DType, Error, Result, Source};

/// No header is read beyond this. A name or an attribute of a damaged file can claim any length.
const LONGEST: u64 = 64 << 20;
/// How much of a file is read for its header the first time.
const FIRST: u64 = 64 << 10;

#[derive(Hash)]
pub struct Header {
    pub dimensions: Vec<Dimension>,
    pub attributes: Vec<Attribute>,
    pub variables: Vec<Variable>,
    /// How many bytes it takes.
    pub size: usize,
}

#[derive(Hash)]
pub struct Dimension {
    pub name: String,
    pub size: u64,
}

#[derive(Hash)]
pub struct Attribute {
    pub name: String,
    pub is_text: bool,
    pub dtype: DType,
    /// The values as the file has them, with the highest byte first.
    pub bytes: Vec<u8>,
}

#[derive(Hash)]
pub struct Variable {
    pub name: String,
    pub dimensions: Vec<usize>,
    pub shape: Vec<u64>,
    pub attributes: Vec<Attribute>,
    pub dtype: DType,
    /// Its first byte in the file.
    pub begin: u64,
    /// The bytes from one record to the next one, if it has records.
    pub record: Option<u64>,
}

/// Why the header could not be understood.
enum Stop {
    /// It goes on behind these bytes, at least up to this one.
    Cut(u64),
    Wrong(Error),
}

fn damaged<T>(what: &str) -> Result<T, Stop> {
    Err(Stop::Wrong(Error::File(format!("the file is damaged: {what}"))))
}

pub fn header_of(file: &dyn Source) -> Result<Header> {
    let mut size = FIRST;
    loop {
        size = size.min(file.size());
        let bytes = file.read_range(0..size)?;
        match parse(&bytes, file.size()) {
            Ok(header) => return Ok(header),
            Err(Stop::Wrong(error)) => return Err(error),
            Err(Stop::Cut(end)) if end > file.size() => {
                return Err(Error::File("the file is damaged: it ends within its header".into()));
            }
            Err(Stop::Cut(end)) if end > LONGEST => {
                return Err(Error::Unsupported(
                    "the header of this file is longer than 64 MB".into(),
                ));
            }
            Err(Stop::Cut(end)) => size = end.max(size * 4),
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    version: u8,
}

impl<'a> Reader<'a> {
    fn take(&mut self, size: u64) -> Result<&'a [u8], Stop> {
        let end = (self.at as u64).saturating_add(size);
        if end > self.bytes.len() as u64 {
            return Err(Stop::Cut(end));
        }
        let taken = &self.bytes[self.at..end as usize];
        self.at = end as usize;
        Ok(taken)
    }

    fn int(&mut self) -> Result<u32, Stop> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn long(&mut self) -> Result<u64, Stop> {
        Ok(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// A count or a size, which has eight bytes in CDF-5, and four in the others.
    fn count(&mut self) -> Result<u64, Stop> {
        if self.version == 5 {
            self.long()
        } else {
            self.int().map(u64::from)
        }
    }

    /// So many bytes, and what fills up the last four of them.
    fn padded(&mut self, size: u64) -> Result<&'a [u8], Stop> {
        let bytes = self.take(size)?;
        self.take(size.wrapping_neg() % 4)?;
        Ok(bytes)
    }

    fn text(&mut self) -> Result<String, Stop> {
        let size = self.count()?;
        Ok(String::from_utf8_lossy(self.padded(size)?).into_owned())
    }

    /// The items behind a tag. There is a zero instead if there are none.
    fn list<T>(&mut self, tag: u32, mut item: impl FnMut(&mut Self) -> Result<T, Stop>) -> Result<Vec<T>, Stop> {
        let found = self.int()?;
        let count = self.count()?;
        if found != tag && (found, count) != (0, 0) {
            return damaged("a list in its header has the wrong mark");
        }
        // No room for so many before they are there, because any number can stand here.
        (0..count).map(|_| item(self)).collect()
    }

    fn dtype(&mut self) -> Result<(DType, bool), Stop> {
        let kind = self.int()?;
        let dtype = match kind {
            1 => DType::Int8,
            2 | 7 => DType::UInt8,
            3 => DType::Int16,
            4 => DType::Int32,
            5 => DType::Float32,
            6 => DType::Float64,
            8 => DType::UInt16,
            9 => DType::UInt32,
            10 => DType::Int64,
            11 => DType::UInt64,
            _ => return damaged("it has values of an unknown type"),
        };
        Ok((dtype, kind == 2))
    }

    fn attribute(&mut self) -> Result<Attribute, Stop> {
        let name = self.text()?;
        let (dtype, is_text) = self.dtype()?;
        let size = self.count()?.saturating_mul(dtype.size() as u64);
        let bytes = self.padded(size)?.to_vec();
        Ok(Attribute {
            name,
            is_text,
            dtype,
            bytes,
        })
    }
}

fn parse(bytes: &[u8], file_size: u64) -> Result<Header, Stop> {
    let mut reader = Reader {
        bytes,
        at: 0,
        version: 0,
    };
    reader.version = match reader.take(4) {
        Ok([b'C', b'D', b'F', version @ (1 | 2 | 5)]) => *version,
        Ok([0x89, b'H', b'D', b'F']) => {
            return Err(Stop::Wrong(Error::Unsupported(
                "this is a netCDF-4 file, which is HDF5".into(),
            )));
        }
        _ => return Err(Stop::Wrong(Error::File("this is no netCDF classic file".into()))),
    };
    let records = reader.count()?;
    // Whoever writes a stream does not know the number of records before the end.
    let is_stream = records
        == if reader.version == 5 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
    let dimensions = reader.list(10, |reader| {
        Ok(Dimension {
            name: reader.text()?,
            size: reader.count()?,
        })
    })?;
    let record = dimensions.iter().position(|dimension| dimension.size == 0);
    let attributes = reader.list(12, Reader::attribute)?;
    let mut variables = reader.list(11, |reader| {
        let name = reader.text()?;
        let ranks = reader.count()?;
        let ids = (0..ranks).map(|_| reader.count()).collect::<Result<Vec<u64>, _>>()?;
        let attributes = reader.list(12, Reader::attribute)?;
        let (dtype, _) = reader.dtype()?;
        reader.count()?; // Its size, which is wrong for large ones, and follows from the shape.
        let begin = if reader.version == 1 {
            reader.int()?.into()
        } else {
            reader.long()?
        };
        let mut variable = Variable {
            name,
            dimensions: Vec::new(),
            shape: Vec::new(),
            attributes,
            dtype,
            begin,
            record: None,
        };
        for (axis, id) in ids.into_iter().enumerate() {
            let Some(dimension) = usize::try_from(id).ok().and_then(|id| dimensions.get(id)) else {
                return damaged("a variable has a dimension that is not there");
            };
            if dimension.size == 0 {
                if axis > 0 || Some(id as usize) != record {
                    return damaged("a dimension without a size is not the first one of a variable");
                }
                variable.record = Some(0);
            }
            variable.dimensions.push(id as usize);
            variable.shape.push(dimension.size);
        }
        Ok(variable)
    })?;

    // One record of each variable, filled up to four bytes, follows the other. But a single one is not filled up.
    let sizes: Option<Vec<u64>> = variables
        .iter()
        .filter(|variable| variable.record.is_some())
        .map(|variable| {
            let size = variable.dtype.size() as u64;
            variable.shape[1..]
                .iter()
                .try_fold(size, |size, side| size.checked_mul(*side))
        })
        .collect();
    let distance = match sizes.as_deref() {
        Some([]) => Some(0),
        Some([size]) => Some(*size),
        Some(sizes) => sizes
            .iter()
            .try_fold(0u64, |sum, size| sum.checked_add(size.checked_next_multiple_of(4)?)),
        None => None,
    };
    let Some(distance) = distance else {
        return damaged("its records are larger than any file");
    };
    let first = variables
        .iter()
        .filter(|one| one.record.is_some())
        .map(|one| one.begin)
        .min();
    let records = match first {
        Some(first) if is_stream => file_size.saturating_sub(first) / distance.max(1),
        _ if is_stream => 0,
        _ => records,
    };
    for variable in &mut variables {
        if let Some(record) = &mut variable.record {
            *record = distance;
            variable.shape[0] = records;
        }
    }
    let mut dimensions = dimensions;
    if let Some(record) = record {
        dimensions[record].size = records;
    }
    Ok(Header {
        dimensions,
        attributes,
        variables,
        size: reader.at,
    })
}
