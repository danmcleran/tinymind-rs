use crate::int8::Requantizer;
use crate::int8::weight_blob::{
    check_weight_blob, crc32, i16_array, i32_array, read_f32, read_i8, read_i32, read_requantizer,
    requantizer_array, u8_array, view_i8,
};

/// The checks never panic, for any bytes, length (up to 40), layout hash
/// and payload size, and accept only a blob whose payload fits in it.
#[kani::proof]
#[kani::unwind(41)]
fn check_weight_blob_never_panics() {
    let blob: [i8; 40] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= 40);
    let bytes = blob.get(..len).unwrap_or(&[]);
    if let Ok(header) = check_weight_blob(bytes, kani::any(), kani::any()) {
        assert!(32 + header.payload_size as usize <= len);
    }
}

/// The field decoders never panic, for any bytes and any offset.
#[kani::proof]
#[kani::unwind(13)]
fn decoders_never_panic() {
    let payload: [i8; 12] = kani::any();
    let at: usize = kani::any();
    let _ = read_i32(&payload, at, kani::any(), kani::any());
    let _ = read_i8(&payload, at);
    let _ = read_f32(&payload, at);
    let _ = i32_array::<2>(&payload, at);
    let _ = i16_array::<3>(&payload, at);
    let _ = u8_array::<3>(&payload, at);
    let _ = view_i8::<4>(&payload, at);
    let _ = requantizer_array::<1>(&payload, at);
    if let Some(rq) = read_requantizer(&payload, at) {
        let Requantizer {
            multiplier,
            shift,
            qmin,
            qmax,
            ..
        } = rq;
        assert!(multiplier >= 0 && (-31..=31).contains(&shift) && qmin <= qmax);
    }
}

/// The table-driven CRC-32 equals the bit-by-bit definition (reflected
/// polynomial 0xEDB88320, initial and final inversion).
#[kani::proof]
#[kani::unwind(9)]
fn crc32_is_the_bitwise_crc() {
    let data: [u8; 2] = kani::any();
    let mut crc = !0u32;
    for &b in &data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    assert_eq!(crc32(&data), !crc);
}
