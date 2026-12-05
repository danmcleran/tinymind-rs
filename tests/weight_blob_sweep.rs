// Sweep of the weight-blob runtime (`int8::weight_blob`) against tinymind
// (C++)'s `cpp/qweightblob.hpp`: CRC-32 of random data, `check_weight_blob`
// on valid and damaged blobs, and the field decoders on random bytes.
// tests/golden/weight_blob/stdout.txt is the output of
// scripts/cpp/weight_blob_sweep.cpp, which draws the same blobs and bytes
// (scripts/compare-with-cpp.sh rebuilds it and diffs it with the golden).

mod common;

use std::fmt::Write;

use tinymind::int8::Requantizer;
use tinymind::int8::weight_blob::{
    WEIGHT_BLOB_MAGIC, WeightBlobError, check_weight_blob, crc32, crc32_update, i16_array,
    read_f32, read_i8, read_i16s, read_i32, read_i32s, read_requantizers,
};

/// The C++ program's generator.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A draw in `[0, n)`, from the high bits (the low bits cycle).
    fn pick(&mut self, n: u32) -> u32 {
        (self.next() >> 8) % n
    }

    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
}

fn put_le32(p: &mut [u8], v: u32) {
    p[..4].copy_from_slice(&v.to_le_bytes());
}

/// A blob as tinymind (C++)'s `weights_blob()` writes it.
fn make_blob(b: &mut [u8], layout: u32, payload: &[u8], version: u32) -> usize {
    put_le32(b, WEIGHT_BLOB_MAGIC);
    b[4..8].copy_from_slice(&[1, 0, 32, 0]);
    put_le32(&mut b[8..], layout);
    put_le32(&mut b[12..], payload.len() as u32);
    put_le32(&mut b[16..], crc32(payload));
    put_le32(&mut b[20..], version);
    put_le32(&mut b[24..], 0);
    fix_header_crc(b);
    b[32..32 + payload.len()].copy_from_slice(payload);
    32 + payload.len()
}

fn fix_header_crc(b: &mut [u8]) {
    let crc = crc32(&b[..28]);
    put_le32(&mut b[28..], crc);
}

fn name(status: Result<(), WeightBlobError>) -> &'static str {
    match status {
        Ok(()) => "ok",
        Err(e) => e.name(),
    }
}

fn sweep() -> String {
    let mut out = String::new();
    let mut rng = Lcg(0x5EED_0B10);

    for _ in 0..40 {
        let n = rng.pick(81) as usize;
        let data: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
        let cut = if n == 0 {
            0
        } else {
            rng.pick(n as u32 + 1) as usize
        };
        let whole = crc32(&data);
        let parts = crc32_update(crc32(&data[..cut]), &data[cut..]);
        let same = if whole == parts { "same" } else { "DIFFERENT" };
        writeln!(out, "crc n={n} 0x{whole:08x} {same}").unwrap();
    }

    for t in 0..300 {
        let n = rng.pick(49);
        let payload: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
        let layout = rng.next();
        let version = rng.next();
        let mut blob = [0u8; 96];
        let mut size = make_blob(&mut blob, layout, &payload, version);
        let (mut want_layout, mut want_size) = (layout, n);
        let kind = rng.pick(9);
        let mut detail = 0u32;
        match kind {
            0 => {
                detail = rng.pick(4);
                for _ in 0..detail {
                    blob[size] = rng.byte();
                    size += 1;
                }
            }
            1 => {
                detail = rng.pick(size as u32 * 8);
                blob[(detail / 8) as usize] ^= 1 << (detail % 8);
            }
            2 => {
                detail = rng.pick(size as u32);
                size = detail as usize;
            }
            3 => want_layout = layout ^ (1 << rng.pick(32)),
            4 => want_size = n + 1 + rng.pick(8),
            5 => {
                detail = 2 + rng.pick(3);
                blob[4] = detail as u8;
                fix_header_crc(&mut blob);
            }
            6 => {
                detail = 16 + rng.pick(32);
                blob[6] = detail as u8;
                fix_header_crc(&mut blob);
            }
            7 => {
                detail = n + 1 + rng.pick(16);
                put_le32(&mut blob[12..], detail);
                fix_header_crc(&mut blob);
                want_size = detail;
            }
            _ => {
                if n != 0 {
                    detail = rng.pick(n);
                    let k = 32 + detail as usize;
                    blob[k] = blob[k].wrapping_add(1 + rng.pick(255) as u8);
                }
            }
        }
        let bytes: Vec<i8> = blob[..size].iter().map(|&b| b as i8).collect();
        let checked = check_weight_blob(&bytes, want_layout, want_size);
        write!(
            out,
            "blob {t} n={n} kind={kind} detail={detail}: {}",
            name(checked.map(|_| ()))
        )
        .unwrap();
        if let Ok(h) = checked {
            write!(
                out,
                " layout=0x{:08x} size={} crc=0x{:08x} version={}",
                h.layout_hash, h.payload_size, h.payload_crc, h.model_version
            )
            .unwrap();
        }
        writeln!(out).unwrap();
    }

    for t in 0..200 {
        let mut p = [0u8; 36];
        for b in p.iter_mut() {
            *b = rng.byte();
        }
        if rng.pick(2) != 0 {
            let v = rng.pick(400) as i32 - 200;
            put_le32(&mut p, v as u32);
        }
        if rng.pick(2) != 0 {
            let v = rng.pick(80) as i32 - 40;
            put_le32(&mut p[4..], v as u32);
        }
        if rng.pick(2) != 0 {
            p[3] &= 0x7F;
        }
        if rng.pick(2) != 0 {
            p[15] &= 0x7F;
            let v = rng.pick(80) as i32 - 40;
            put_le32(&mut p[16..], v as u32);
        }
        let lo = rng.pick(64) as i32 - 32;
        let hi = lo + rng.pick(64) as i32;
        let b: Vec<i8> = p.iter().map(|&x| x as i8).collect();
        // The C++ decoders store the value read even when it is out of range
        // (readInt8 clamped); these return None, so read it whole to print it.
        let raw = |at| read_i32(&b, at, i32::MIN, i32::MAX).unwrap();
        let i32ok = read_i32(&b, 4, lo, hi);
        let i8ok = read_i8(&b, 0);
        let i8v = i8ok.unwrap_or_else(|| raw(0).clamp(-128, 127) as i8);
        let f = read_f32(&b, 8).to_bits();
        let mut ints = [0i32; 3];
        assert!(read_i32s(&b, 12, &mut ints));
        let zero = Requantizer {
            multiplier: 0,
            shift: 0,
            zero_point: 0,
            qmin: 0,
            qmax: 0,
        };
        let mut rq = [zero; 2];
        let rqok = read_requantizers(&b, 0, &mut rq);
        let ok = |v: bool| if v { "ok" } else { "out" };
        writeln!(
            out,
            "fields {t}: i32[{lo},{hi}] {} {}, i8 {} {i8v}, f32 0x{f:08x}, i32s {} {} {}, rq {} {} {} {} {} {} / {} {} {} {} {}",
            ok(i32ok.is_some()),
            raw(4),
            ok(i8ok.is_some()),
            ints[0],
            ints[1],
            ints[2],
            ok(rqok),
            rq[0].multiplier,
            rq[0].shift,
            rq[0].zero_point,
            rq[0].qmin,
            rq[0].qmax,
            rq[1].multiplier,
            rq[1].shift,
            rq[1].zero_point,
            rq[1].qmin,
            rq[1].qmax
        )
        .unwrap();
    }

    // read_i16s (C++ readInt16s), appended after the lines above.
    for t in 0..40 {
        let mut p = [0i8; 16];
        for b in &mut p {
            *b = rng.byte() as i8;
        }
        let at = 1 + 2 * rng.pick(3) as usize;
        let mut v = [0i16; 5];
        assert!(read_i16s(&p, at, &mut v));
        assert_eq!(i16_array::<5>(&p, at), Some(v));
        writeln!(
            out,
            "i16s {t} at {at}: {} {} {} {} {}",
            v[0], v[1], v[2], v[3], v[4]
        )
        .unwrap();
    }
    // Past the end: false, and the values that fit are still read.
    let mut v = [0i16; 3];
    assert!(!read_i16s(&[1, 0, 2, 0, 3], 0, &mut v));
    assert_eq!(v, [1, 2, 0]);
    out
}

#[test]
fn weight_blob_matches_cpp_golden() {
    let golden = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/weight_blob/stdout.txt"
    ))
    .unwrap();
    common::assert_same("weight_blob stdout.txt", sweep().as_bytes(), &golden);
}
