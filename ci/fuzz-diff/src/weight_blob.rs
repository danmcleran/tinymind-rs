//! The Rust half of `harness/fuzz_weight_blob.cpp`: the same input decoded
//! the same way, through `tinymind::int8::weight_blob`. The input layout is
//! in the C++ file's header.
//!
//! After the part both halves share (whose outputs go into the digest), the
//! Rust half also calls every decoder where the C++ cannot: at offsets past
//! the payload, up to `usize::MAX`, and on cut-short copies of the blob. It
//! asserts what the module documents (a read past the end gives `false` or
//! `None`; one inside it gives the little-endian value), so a violation
//! aborts the run like a digest difference.

use crate::fuzz_harness::Digest;
use tinymind::int8::Requantizer;
use tinymind::int8::weight_blob::{
    self, WEIGHT_BLOB_FORMAT_VERSION, WEIGHT_BLOB_HEADER_SIZE, WEIGHT_BLOB_MAGIC, WeightBlobError,
};

const MAX_BLOB: usize = 8192;
const MAX_OPS: usize = 16;

/// C++ `WeightBlobStatus` as a number (`Ok` is 0).
fn status(result: &Result<weight_blob::WeightBlobHeader, WeightBlobError>) -> u8 {
    match result {
        Ok(_) => 0,
        Err(WeightBlobError::TooSmall) => 1,
        Err(WeightBlobError::BadMagic) => 2,
        Err(WeightBlobError::BadHeaderCrc) => 3,
        Err(WeightBlobError::UnsupportedVersion) => 4,
        Err(WeightBlobError::LayoutMismatch) => 5,
        Err(WeightBlobError::BadPayloadSize) => 6,
        Err(WeightBlobError::BadPayloadCrc) => 7,
        Err(WeightBlobError::ParameterOutOfRange) => 8,
        Err(error) => panic!("an error the C++ does not have: {error:?}"),
    }
}

fn le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn as_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

fn as_u8(bytes: &[i8]) -> Vec<u8> {
    bytes.iter().map(|&b| b as u8).collect()
}

/// One decoder operation from the input.
#[derive(Clone, Copy)]
struct Op {
    kind: u8,
    offset: usize,
    count: u8,
}

impl Op {
    /// Values read and bytes needed.
    fn shape(self) -> (usize, usize) {
        let count = usize::from(self.count);
        match self.kind {
            0 => (count % 17, 4 * (count % 17)),
            1 => (count % 17, 2 * (count % 17)),
            2..=4 => (1, 4),
            5 => (count % 9, 12 * (count % 9)),
            _ => (count, count),
        }
    }

    fn bounds(self) -> (i32, i32) {
        let lo = -(1i64 << (self.count % 32));
        let hi = (1i64 << (self.count % 31)) - 1;
        (lo as i32, hi as i32)
    }
}

/// `fuzz_weight_blob.cpp`'s digest of `data`.
pub fn input(data: &[u8]) -> u64 {
    let mut d = Digest::new();
    if data.len() < 8 {
        return d.0;
    }
    let flags = data[0];
    let layout_hash = le32(&data[1..5]);
    let payload_size = u32::from(data[5]) | (u32::from(data[6]) << 8);
    let ops = usize::from(data[7]).min(MAX_OPS).min((data.len() - 8) / 4);
    let ops: Vec<Op> = data[8..8 + 4 * ops]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|op| Op {
            kind: op[0] % 7,
            offset: usize::from(op[1]) | (usize::from(op[2]) << 8),
            count: op[3],
        })
        .collect();
    let rest = &data[8 + 4 * ops.len()..];
    let mut blob = rest[..rest.len().min(MAX_BLOB)].to_vec();

    if blob.len() >= WEIGHT_BLOB_HEADER_SIZE {
        if flags & 1 != 0 {
            blob[0..4].copy_from_slice(&WEIGHT_BLOB_MAGIC.to_le_bytes());
            blob[4..6].copy_from_slice(&WEIGHT_BLOB_FORMAT_VERSION.to_le_bytes());
            blob[6..8].copy_from_slice(&(WEIGHT_BLOB_HEADER_SIZE as u16).to_le_bytes());
        }
        if flags & 2 != 0 {
            blob[12..16].copy_from_slice(&payload_size.to_le_bytes());
        }
        if flags & 4 != 0 {
            blob[8..12].copy_from_slice(&layout_hash.to_le_bytes());
        }
        if flags & 8 != 0 {
            let available = blob.len() - WEIGHT_BLOB_HEADER_SIZE;
            let n = (payload_size as usize).min(available);
            let crc =
                weight_blob::crc32(&blob[WEIGHT_BLOB_HEADER_SIZE..WEIGHT_BLOB_HEADER_SIZE + n]);
            blob[16..20].copy_from_slice(&crc.to_le_bytes());
        }
        if flags & 16 != 0 {
            let crc = weight_blob::crc32(&blob[..28]);
            blob[28..32].copy_from_slice(&crc.to_le_bytes());
        }
    }

    let blob = as_i8(&blob);
    let checked = weight_blob::check_weight_blob(&blob, layout_hash, payload_size);
    d.bytes(&[status(&checked)]);
    if let Ok(header) = checked {
        for v in [
            header.layout_hash,
            header.payload_size,
            header.payload_crc,
            header.model_version,
        ] {
            d.bytes(&v.to_le_bytes());
        }
    }

    let payload = weight_blob::payload(&blob);
    for &op in &ops {
        let (n, width) = op.shape();
        if op.offset > payload.len() || payload.len() - op.offset < width {
            d.bytes(&[0xFF]);
            continue;
        }
        d.bytes(&[op.kind]);
        decode(payload, op, n, &mut d);
    }

    // Outside the digest: what the C++ cannot be asked.
    for &op in &ops {
        for offset in [
            op.offset,
            op.offset | (usize::from(op.count) << 16),
            usize::MAX - op.offset,
            payload.len().wrapping_sub(usize::from(op.count) % 13),
        ] {
            check_decoders(payload, offset, op);
        }
    }
    check_prefixes(&blob, layout_hash, payload_size, &checked);
    d.0
}

/// `out.len()` values from `offset`, `width` bytes apart, each through `read`. False if one is
/// refused; its place in `out` keeps what it had. The C++ has these loops in the library.
fn read_all<T>(
    offset: usize,
    width: usize,
    out: &mut [T],
    read: impl Fn(usize) -> Option<T>,
) -> bool {
    let mut ok = true;
    for (k, v) in out.iter_mut().enumerate() {
        match read(offset.wrapping_add(width * k)) {
            Some(value) => *v = value,
            None => ok = false,
        }
    }
    ok
}

fn read_i32s(payload: &[i8], offset: usize, out: &mut [i32]) -> bool {
    read_all(offset, 4, out, |at| {
        weight_blob::read_i32(payload, at, i32::MIN, i32::MAX)
    })
}

fn read_i16s(payload: &[i8], offset: usize, out: &mut [i16]) -> bool {
    read_all(offset, 2, out, |at| {
        weight_blob::i16_array::<1>(payload, at).map(|[v]| v)
    })
}

fn read_u8s(payload: &[i8], offset: usize, out: &mut [u8]) -> bool {
    read_all(offset, 1, out, |at| {
        weight_blob::u8_array::<1>(payload, at).map(|[v]| v)
    })
}

/// The C++ stores a requantizer whose values are out of range too, and the digest has it: the
/// Rust gives none, so its bytes are read here.
fn read_requantizers(payload: &[i8], offset: usize, out: &mut [Requantizer]) -> bool {
    let ok = read_all(offset, 12, out, |at| {
        weight_blob::read_requantizer(payload, at)
    });
    for (k, rq) in out.iter_mut().enumerate() {
        let at = offset.wrapping_add(12 * k);
        if weight_blob::read_requantizer(payload, at).is_none() {
            if let Some(bytes) = span(payload, at, 11) {
                *rq = Requantizer {
                    multiplier: le32_at(bytes, 0) as i32,
                    shift: le32_at(bytes, 4) as i32,
                    zero_point: bytes[8],
                    qmin: bytes[9],
                    qmax: bytes[10],
                };
            }
        }
    }
    ok
}

/// The shared part: one operation inside the payload.
fn decode(payload: &[i8], op: Op, n: usize, d: &mut Digest) {
    let offset = op.offset;
    match op.kind {
        0 => {
            let mut out = [0i32; 16];
            assert!(read_i32s(payload, offset, &mut out[..n]));
            for v in &out[..n] {
                d.bytes(&v.to_le_bytes());
            }
        }
        1 => {
            let mut out = [0i16; 16];
            assert!(read_i16s(payload, offset, &mut out[..n]));
            for &v in &out[..n] {
                d.bytes(&i32::from(v).to_le_bytes());
            }
        }
        2 => {
            let (lo, hi) = op.bounds();
            match weight_blob::read_i32(payload, offset, lo, hi) {
                Some(v) => {
                    d.bytes(&[1]);
                    d.bytes(&v.to_le_bytes());
                }
                None => d.bytes(&[0]),
            }
        }
        3 => match weight_blob::read_i8(payload, offset) {
            Some(v) => d.bytes(&[1, v as u8]),
            None => d.bytes(&[0]),
        },
        4 => d.bytes(
            &weight_blob::read_f32(payload, offset)
                .expect("read_f32 refused bytes that exist")
                .to_bits()
                .to_le_bytes(),
        ),
        5 => {
            let mut out = [Requantizer {
                multiplier: 0,
                shift: 0,
                zero_point: 0,
                qmin: 0,
                qmax: 0,
            }; 8];
            let ok = read_requantizers(payload, offset, &mut out[..n]);
            d.bytes(&[u8::from(ok)]);
            for rq in &out[..n] {
                d.bytes(&rq.multiplier.to_le_bytes());
                d.bytes(&rq.shift.to_le_bytes());
                d.bytes(&[rq.zero_point as u8, rq.qmin as u8, rq.qmax as u8]);
            }
        }
        _ => {
            let seed = (offset as u32).wrapping_mul(0x9E37_79B1);
            let bytes = as_u8(&payload[offset..offset + n]);
            d.bytes(&weight_blob::crc32_update(seed, &bytes).to_le_bytes());
        }
    }
}

/// Bytes `n` requantizers occupy: 12 each, but the last one's padding byte
/// is never read (in either library), so it may lie past the end.
fn requantizer_bytes(n: usize) -> usize {
    (12 * n).saturating_sub(1)
}

/// The bytes `[offset, offset + width)` of `payload`, if they exist.
fn span(payload: &[i8], offset: usize, width: usize) -> Option<&[i8]> {
    payload.get(offset..offset.checked_add(width)?)
}

fn le32_at(bytes: &[i8], at: usize) -> u32 {
    u32::from_le_bytes([
        bytes[at] as u8,
        bytes[at + 1] as u8,
        bytes[at + 2] as u8,
        bytes[at + 3] as u8,
    ])
}

/// Every decoder at `offset`, against what the module promises.
fn check_decoders(payload: &[i8], offset: usize, op: Op) {
    let (n, _) = op.shape();
    let n16 = n.min(16);

    let mut i32s = [0i32; 16];
    let ok = read_i32s(payload, offset, &mut i32s[..n16]);
    match span(payload, offset, 4 * n16) {
        Some(bytes) => {
            assert!(ok, "read_i32s refused bytes that exist");
            for (k, v) in i32s[..n16].iter().enumerate() {
                assert_eq!(*v, le32_at(bytes, 4 * k) as i32, "read_i32s value");
            }
        }
        None => assert!(!ok || n16 == 0, "read_i32s read past the end"),
    }

    let mut i16s = [0i16; 16];
    let ok = read_i16s(payload, offset, &mut i16s[..n16]);
    match span(payload, offset, 2 * n16) {
        Some(bytes) => {
            assert!(ok, "read_i16s refused bytes that exist");
            for (k, v) in i16s[..n16].iter().enumerate() {
                let want = u16::from_le_bytes([bytes[2 * k] as u8, bytes[2 * k + 1] as u8]) as i16;
                assert_eq!(*v, want, "read_i16s value");
            }
        }
        None => assert!(!ok || n16 == 0, "read_i16s read past the end"),
    }

    let word = span(payload, offset, 4).map(|b| le32_at(b, 0));
    let (lo, hi) = op.bounds();
    assert_eq!(
        weight_blob::read_i32(payload, offset, lo, hi),
        word.map(|u| u as i32).filter(|v| (lo..=hi).contains(v)),
        "read_i32"
    );
    assert_eq!(
        weight_blob::read_i8(payload, offset),
        word.and_then(|u| i8::try_from(u as i32).ok()),
        "read_i8"
    );
    assert_eq!(
        weight_blob::read_f32(payload, offset).map(f32::to_bits),
        word,
        "read_f32"
    );

    let count = usize::from(op.count);
    let mut u8s = vec![0u8; count];
    let ok = read_u8s(payload, offset, &mut u8s);
    match span(payload, offset, count) {
        Some(bytes) => {
            assert!(ok, "read_u8s refused bytes that exist");
            assert_eq!(u8s, as_u8(bytes), "read_u8s value");
        }
        None => assert!(!ok || count == 0, "read_u8s read past the end"),
    }

    let n9 = n.min(8);
    let mut rqs = [Requantizer {
        multiplier: 0,
        shift: 0,
        zero_point: 0,
        qmin: 0,
        qmax: 0,
    }; 8];
    let ok = read_requantizers(payload, offset, &mut rqs[..n9]);
    match span(payload, offset, requantizer_bytes(n9)) {
        Some(bytes) => {
            let mut valid = true;
            for (k, rq) in rqs[..n9].iter().enumerate() {
                let r = &bytes[12 * k..12 * k + 11];
                let want = Requantizer {
                    multiplier: le32_at(r, 0) as i32,
                    shift: le32_at(r, 4) as i32,
                    zero_point: r[8],
                    qmin: r[9],
                    qmax: r[10],
                };
                assert_eq!(*rq, want, "read_requantizers value");
                valid &= want.multiplier >= 0
                    && (-31..=31).contains(&want.shift)
                    && want.qmin <= want.qmax;
            }
            assert_eq!(ok, valid, "read_requantizers range check");
        }
        None => assert!(!ok || n9 == 0, "read_requantizers read past the end"),
    }

    // The fixed-size forms agree with the slice forms.
    assert_eq!(
        weight_blob::view_i8::<4>(payload, offset).map(|a| a.as_slice()),
        span(payload, offset, 4),
        "view_i8"
    );
    assert_eq!(
        weight_blob::i32_array::<3>(payload, offset).is_some(),
        span(payload, offset, 12).is_some(),
        "i32_array"
    );
    assert_eq!(
        weight_blob::i16_array::<3>(payload, offset).is_some(),
        span(payload, offset, 6).is_some(),
        "i16_array"
    );
    assert_eq!(
        weight_blob::u8_array::<5>(payload, offset).map(|a| a.to_vec()),
        span(payload, offset, 5).map(as_u8),
        "u8_array"
    );
    let rq = weight_blob::read_requantizer(payload, offset);
    let pair = weight_blob::requantizer_array::<2>(payload, offset);
    if span(payload, offset, requantizer_bytes(1)).is_none() {
        assert!(rq.is_none(), "read_requantizer read past the end");
    }
    if span(payload, offset, requantizer_bytes(2)).is_none() {
        assert!(pair.is_none(), "requantizer_array read past the end");
    }
}

/// A blob cut short is refused, never read past its end.
fn check_prefixes(
    blob: &[i8],
    layout_hash: u32,
    payload_size: u32,
    full: &Result<weight_blob::WeightBlobHeader, WeightBlobError>,
) {
    let needed = WEIGHT_BLOB_HEADER_SIZE + payload_size as usize;
    for len in [
        0,
        WEIGHT_BLOB_HEADER_SIZE - 1,
        WEIGHT_BLOB_HEADER_SIZE,
        needed.saturating_sub(1),
        needed,
        blob.len().saturating_sub(1),
    ] {
        let Some(prefix) = blob.get(..len) else {
            continue;
        };
        let result = weight_blob::check_weight_blob(prefix, layout_hash, payload_size);
        if full.is_ok() {
            if len < needed {
                assert_eq!(
                    result,
                    Err(WeightBlobError::TooSmall),
                    "a short blob was accepted"
                );
            } else {
                assert_eq!(result, *full, "bytes past the payload changed the check");
            }
        }
    }
}
