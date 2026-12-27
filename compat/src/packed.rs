//! Files that are packed as a whole, with gzip, bzip2 or compress. They are unpacked into memory when they are opened,
//! and packed with gzip when they are closed.
//!
//! A packed file that ends too early is like any other file that does: what is there can be read. Whoever opens it should
//! tell the user, because a single wrong bit can also look like that. Memory grows with what comes out. The size that somebody wrote into the file only says for how much there should be room, and room takes
//! no memory before something is written there.

use std::fs::File;
use std::io::{self, ErrorKind, Read};

use ::bzip2::bufread::BzDecoder;
use bolide_base::{memory, pool};
use bolide_pack::bzip2;
use bolide_pack::deflate::{self, Packer, Parts, Trouble, Unpacker, Wrapper};

const GZIP: &[u8] = &[0x1f, 0x8b];
const BZIP2: &[u8] = b"BZ";
const COMPRESS: &[u8] = &[0x1f, 0x9d];
/// Old formats that CFITSIO recognizes and cannot unpack: zip, pack and lzh.
const OTHERS: [&[u8]; 3] = [b"PK", &[0x1f, 0x1e], &[0x1f, 0xa0]];

/// Whether a file that begins with these bytes is packed.
pub fn is_packed(start: [u8; 2]) -> bool {
    [GZIP, BZIP2, COMPRESS].contains(&&start[..]) || OTHERS.contains(&&start[..])
}

/// What came out of a packed file.
pub struct Unpacked {
    pub bytes: Vec<u8>,
    /// Whether the end of the packed file is missing. Its checksum stood there, so nobody could check these bytes. What
    /// `compress` wrote has none, and does not show it.
    pub is_cut: bool,
}

/// All that was packed. It is an error when there is nothing.
pub fn unpack(packed: &[u8]) -> io::Result<Unpacked> {
    let mut bytes = Vec::new();
    let is_cut = match packed.get(..2) {
        Some(GZIP) => unpack_gzip(packed, &mut bytes),
        Some(BZIP2) => unpack_bzip2(packed, &mut bytes),
        Some(COMPRESS) => unpack_codes(packed, &mut bytes).map(|()| false),
        _ => Err(ErrorKind::Unsupported.into()),
    }?;
    if bytes.is_empty() {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    // There was a guess for how much there should be room.
    if bytes.capacity() / 2 > bytes.len() {
        bytes.shrink_to_fit();
    }
    Ok(Unpacked { bytes, is_cut })
}

/// Unpack all members of a gzip file, and say whether the last one is cut. Most files have a single one. Tools that use
/// several threads write several, one after the other. Something else behind them does not count.
fn unpack_gzip(packed: &[u8], out: &mut Vec<u8>) -> io::Result<bool> {
    let mut rest = packed;
    if let Some((bytes, read)) = unpack_together(packed) {
        *out = bytes;
        rest = &packed[read..];
    } else if let Some(size) = deflate::size_of_all(packed)
        && out.try_reserve_exact(size + deflate::ROOM_BEHIND).is_ok()
    {
        memory::prefer_large_pages(out.spare_capacity_mut());
    }
    let mut unpacker = Unpacker::default();
    while rest.starts_with(GZIP) {
        match unpacker.unpack_more(rest, Wrapper::Gzip, usize::MAX, out) {
            Ok(read) => rest = &rest[read..],
            Err(Trouble::Cut) => return Ok(true),
            Err(Trouble::Invalid) => return Err(ErrorKind::InvalidData.into()),
            Err(Trouble::TooLong) => return Err(ErrorKind::OutOfMemory.into()),
        }
    }
    Ok(false)
}

/// Unpack a long stream of gzip on several threads, if that works. Returns how many bytes it has as well.
fn unpack_together(packed: &[u8]) -> Option<(Vec<u8>, usize)> {
    let threads = pool::available();
    let mut parts = Parts::new(packed, threads)?;
    memory::prefer_large_pages(parts.room());
    pool::run(parts.count(), threads, |part| parts.unpack(part));
    parts.finish()
}

/// The same as [`unpack_gzip`] for bzip2, whose blocks have checksums of their own.
fn unpack_bzip2(packed: &[u8], out: &mut Vec<u8>) -> io::Result<bool> {
    /// So many blocks for each thread, because some take longer than others.
    const FOR_EACH_THREAD: usize = 2;
    let threads = pool::available();
    let mut at_once = if threads > 1 { FOR_EACH_THREAD * threads } else { 1 };
    let mut rest = packed;
    while rest.starts_with(BZIP2) {
        let run = |n: usize, work: &(dyn Fn(usize) + Sync)| pool::run(n, threads, work);
        rest = &rest[bzip2::unpack_together(rest, at_once, &run, out)..];
        if !rest.starts_with(BZIP2) {
            break;
        }
        // The next one is damaged, or cut, or from before 1997. The library knows which, and so do the others behind it.
        let mut member = BzDecoder::new(rest);
        match member.read_to_end(out) {
            Ok(_) => rest = member.into_inner(),
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(true),
            Err(error) => return Err(error),
        }
        at_once = 1;
    }
    Ok(false)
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
        let whole = |packed: &[u8]| unpack(packed).ok().filter(|unpacked| !unpacked.is_cut).unwrap().bytes;
        assert!(whole(&long) == bytes);
        for (behind, more) in [(&short[..], &b"short"[..]), (b"something else", b"")] {
            assert!(whole(&[&long, behind].concat()) == [&bytes, more].concat());
        }
        assert!(whole(&[&short[..], &long].concat()) == [b"short", &bytes[..]].concat());

        let part = unpack(&long[..long.len() / 2]).unwrap();
        assert!(part.is_cut && part.bytes.len() > bytes.len() / 3 && bytes.starts_with(&part.bytes));
        let begun = unpack(&[&long[..], b"\x1f\x8b"].concat()).unwrap();
        assert!(begun.is_cut && begun.bytes == bytes);
        let middle = long.len() / 2;
        long[middle] ^= 1;
        assert!(unpack(&long).is_err());
    }

    fn members(kind: &[u8], contents: &[&[u8]]) -> Vec<Vec<u8>> {
        let pack = |content: &&[u8]| {
            let mut out = Vec::new();
            if kind == GZIP {
                Packer::default().pack_into(content, Wrapper::Gzip, &mut out).unwrap();
            } else {
                bzip2::Packer::default().pack(content, &mut out);
            }
            out
        };
        contents.iter().map(pack).collect()
    }

    #[test]
    fn what_is_missing_is_said() {
        let content: Vec<u8> = (0..100_u32).flat_map(|i| (i * i).to_be_bytes()).collect();
        for kind in [GZIP, BZIP2] {
            let two = members(kind, &[&content, b"more"]);
            let all = two.concat();
            for size in 2..all.len() {
                let unpacked = unpack(&all[..size]);
                let Ok(Unpacked { bytes, is_cut }) = unpacked else {
                    // Nothing has come out yet.
                    assert!(size < two[0].len(), "{size}");
                    continue;
                };
                assert!([&content[..], b"more"].concat().starts_with(&bytes), "{size}");
                // One byte of the next one does not say what it is.
                assert_eq!(is_cut, size != two[0].len() && size != two[0].len() + 1, "{size}");
                assert!(size < two[0].len() || bytes.len() >= content.len(), "{size}");
            }
        }
    }

    #[test]
    fn empty_members_take_no_time() {
        for kind in [GZIP, BZIP2] {
            let one = members(kind, &[b"", b"content"]);
            let file = [one[0].repeat(250_000), one[1].clone()].concat();
            let begin = std::time::Instant::now();
            let unpacked = unpack(&file).unwrap();
            assert!(unpacked.bytes == b"content" && !unpacked.is_cut);
            // It would take minutes to look for the best way again for each of them.
            assert!(begin.elapsed().as_secs() < 5, "{:?}", begin.elapsed());
            // They have no room that was only a guess.
            assert!(unpacked.bytes.capacity() < 1000);
        }
    }
}
