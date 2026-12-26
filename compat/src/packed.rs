//! Files that are packed as a whole, with gzip, bzip2 or compress. They are unpacked into memory when they are opened,
//! and packed with gzip when they are closed.
//!
//! A packed file that ends too early is like any other file that does: what is there can be read. Memory grows with
//! what comes out. The size that somebody wrote into the file only says for how much there should be room, and room takes
//! no memory before something is written there.

use std::fs::File;
use std::io::{self, ErrorKind, Read};

use bolide_base::{memory, pool};
use bolide_pack::deflate::{self, Packer, Parts, Trouble, Wrapper};
use bzip2::bufread::BzDecoder;

const GZIP: &[u8] = &[0x1f, 0x8b];
const BZIP2: &[u8] = b"BZ";
const COMPRESS: &[u8] = &[0x1f, 0x9d];
/// Old formats that CFITSIO recognizes and cannot unpack: zip, pack and lzh.
const OTHERS: [&[u8]; 3] = [b"PK", &[0x1f, 0x1e], &[0x1f, 0xa0]];

/// Whether a file that begins with these bytes is packed.
pub fn is_packed(start: [u8; 2]) -> bool {
    [GZIP, BZIP2, COMPRESS].contains(&&start[..]) || OTHERS.contains(&&start[..])
}

/// All that was packed. It is an error when there is nothing.
pub fn unpack(packed: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    match packed.get(..2) {
        Some(GZIP) => unpack_members(packed, GZIP, &mut out, |packed, out| {
            // Most files have a single one. Of several, those behind the first come one after the other.
            if out.is_empty() {
                if let Some((bytes, read)) = unpack_together(packed) {
                    *out = bytes;
                    return Ok(&packed[read..]);
                }
                if let Some(size) = deflate::size_of_all(packed)
                    && out.try_reserve_exact(size + deflate::ROOM_BEHIND).is_ok()
                {
                    memory::prefer_large_pages(out.spare_capacity_mut());
                }
            }
            match deflate::unpack_more(packed, Wrapper::Gzip, usize::MAX, out) {
                Ok(read) => Ok(&packed[read..]),
                Err(Trouble::Cut) => Err(ErrorKind::UnexpectedEof.into()),
                Err(Trouble::Invalid) => Err(ErrorKind::InvalidData.into()),
                Err(Trouble::TooLong) => Err(ErrorKind::OutOfMemory.into()),
            }
        }),
        Some(BZIP2) => unpack_members(packed, BZIP2, &mut out, |packed, out| {
            let mut member = BzDecoder::new(packed);
            member.read_to_end(out).map(|_| member.into_inner())
        }),
        Some(COMPRESS) => unpack_codes(packed, &mut out),
        _ => Err(ErrorKind::Unsupported.into()),
    }?;
    if out.is_empty() {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    Ok(out)
}

/// Unpack a long stream of gzip on several threads, if that works. Returns how many bytes it has as well.
fn unpack_together(packed: &[u8]) -> Option<(Vec<u8>, usize)> {
    let threads = pool::available();
    let mut parts = Parts::new(packed, threads)?;
    memory::prefer_large_pages(parts.room());
    pool::run(parts.count(), threads, |part| parts.unpack(part));
    parts.finish()
}

/// Tools that use several threads write several members, one after the other. Something else behind them does not
/// count.
fn unpack_members<'a>(
    mut packed: &'a [u8],
    start: &[u8],
    out: &mut Vec<u8>,
    unpack: impl Fn(&'a [u8], &mut Vec<u8>) -> io::Result<&'a [u8]>,
) -> io::Result<()> {
    while packed.starts_with(start) {
        packed = match unpack(packed, out) {
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(()),
            rest => rest?,
        };
    }
    Ok(())
}

/// What `compress` wrote: numbers of 9 bits and more, lowest bits first. Each one is a byte, or something that was
/// there already: what an earlier number stood for, with the byte that followed it.
fn unpack_codes(packed: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    const CLEAR: usize = 256;
    let [_, _, flags, packed @ ..] = packed else {
        return Ok(());
    };
    let widest = usize::from(flags & 0x1f);
    let can_clear = flags & 0x80 != 0;
    if !(9..=16).contains(&widest) {
        return Err(ErrorKind::InvalidData.into());
    }
    let first = CLEAR + usize::from(can_clear);
    // Where in `out` numbers from `first` on have their bytes, and how many.
    let mut known: Vec<(usize, usize)> = Vec::new();
    let mut last = None;
    let mut width = 9;
    // Numbers come in groups of eight. When the width changes, the rest of a group is empty.
    let mut group = packed;
    let mut index = 0;
    loop {
        let is_full = width < widest && first + known.len() >= 1 << width;
        if is_full || index == 8 {
            group = group.get(width..).unwrap_or_default();
            index = 0;
            width += usize::from(is_full);
        }
        let from = index * width;
        if from + width > group.len() * 8 {
            return Ok(());
        }
        let bytes = group[from / 8..].iter().take(3);
        let bits = bytes.rev().fold(0, |bits, &byte| bits << 8 | usize::from(byte));
        let code = bits >> (from % 8) & ((1 << width) - 1);
        index += 1;
        if code == CLEAR && can_clear {
            known.clear();
            last = None;
            group = group.get(width..).unwrap_or_default();
            (index, width) = (0, 9);
            continue;
        }
        if let Some((at, length)) = last
            && first + known.len() < 1 << widest
        {
            known.push((at, length + 1));
        }
        let begin = out.len();
        if let Ok(byte) = u8::try_from(code) {
            out.push(byte);
        } else {
            let (at, length) = *known.get(code - first).ok_or(ErrorKind::InvalidData)?;
            out.try_reserve(length).map_err(|_| ErrorKind::OutOfMemory)?;
            // The last byte can be the first one that comes out here.
            for at in at..at + length {
                out.push(out[at]);
            }
        }
        last = Some((begin, out.len() - begin));
    }
}

/// Pack everything into a new file, as fast as it goes.
pub fn pack(bytes: &[u8], file: &File) -> io::Result<()> {
    Packer::default().pack_into(bytes, Wrapper::Gzip, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_long_files() {
        // Numbers with some noise. They take a few megabytes, so several threads unpack them.
        let mut number = 1_u32;
        let mut noise = || {
            number = number.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (number >> 25) as u16
        };
        let numbers = (0..2_000_000).map(|i| 1000 + (i / 5000) as u16 + noise());
        let bytes: Vec<u8> = numbers.flat_map(u16::to_be_bytes).collect();
        let packed = |bytes: &[u8]| {
            let mut out = Vec::new();
            Packer::default().pack_into(bytes, Wrapper::Gzip, &mut out).unwrap();
            out
        };
        let (mut long, short) = (packed(&bytes), packed(b"short"));
        assert!(unpack(&long).unwrap() == bytes);
        for (behind, more) in [
            (&short[..], &b"short"[..]),
            (b"something else", b""),
            (b"\x1f\x8b", b""),
        ] {
            assert!(unpack(&[&long, behind].concat()).unwrap() == [&bytes, more].concat());
        }
        assert!(unpack(&[&short[..], &long].concat()).unwrap() == [b"short", &bytes[..]].concat());

        let part = unpack(&long[..long.len() / 2]).unwrap();
        assert!(part.len() > bytes.len() / 3 && bytes.starts_with(&part));
        let middle = long.len() / 2;
        long[middle] ^= 1;
        assert!(unpack(&long).is_err());
    }
}
