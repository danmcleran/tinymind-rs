//! Prints a Q-format value as the number it holds, exactly, with integers alone.

use core::fmt;

/// Fractional digits that are kept: `raw / 2^frac` has at most `frac` of them, and `frac`
/// is at most 31.
const FRACTION: usize = 31;
/// Where the decimal point stands: after the ten digits of 2^31 and one place that rounding
/// up may need.
const POINT: usize = 11;

/// Writes `raw / 2^frac`, for `|raw| <= 2^31` and `1 <= frac <= 31`: every digit, or as many
/// as the precision asks for (31 at most), rounded to nearest with ties to even as an `f64`
/// is. Sign, width, fill and alignment work as for the other numbers.
pub(super) fn fmt_value(raw: i64, frac: u32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let magnitude = raw.unsigned_abs();
    let frac = frac & 31;
    let one = 1u64 << frac;
    let mut text = [b'0'; POINT + 1 + FRACTION];

    let mut start = POINT;
    let mut whole = (magnitude >> frac) as u32;
    for (place, digit) in text[..POINT].iter_mut().enumerate().rev() {
        if whole == 0 && start < POINT {
            break;
        }
        *digit = b'0' + (whole % 10) as u8;
        whole /= 10;
        start = place;
    }

    text[POINT] = b'.';
    let mut end = POINT + 1;
    let mut rest = magnitude & (one - 1);
    let wanted = f.precision();
    for digit in text[POINT + 1..]
        .iter_mut()
        .take(wanted.unwrap_or(FRACTION))
    {
        if wanted.is_none() && rest == 0 {
            break;
        }
        rest *= 10;
        *digit = b'0' + (rest >> frac) as u8;
        rest &= one - 1;
        end += 1;
    }

    // Round up from the last digit on, over every 9 before it.
    let mut digits = text.iter_mut().take(end).rev().filter(|d| **d != b'.');
    let mut last = digits.next();
    let odd = last.as_ref().is_some_and(|d| **d & 1 == 1);
    if rest * 2 > one || (rest * 2 == one && odd) {
        while let Some(digit) = last {
            if *digit < b'9' {
                *digit += 1;
                break;
            }
            *digit = b'0';
            last = digits.next();
        }
    }
    // 9.96 to one digit is 10.0.
    if start > 0 && text.get(start - 1).is_some_and(|d| *d != b'0') {
        start -= 1;
    }
    // Without fractional digits there is no point either.
    let end = if end == POINT + 1 { POINT } else { end };
    let text = text.get(start..end).unwrap_or_default();
    f.pad_integral(raw >= 0, "", core::str::from_utf8(text).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use std::format;
    use std::string::{String, ToString};

    use crate::{Q8_8, Q16_16, QValue, QValueRoundUp, Saturating};

    /// Every form against what `f64`, which holds each value exactly, prints with the same
    /// number of digits.
    fn as_f64_prints(shown: &dyn Fn(Option<usize>) -> String, padded: [String; 3], value: f64) {
        let all = shown(None);
        let digits = all
            .split_once('.')
            .map_or(0, |(_, fraction)| fraction.len());
        assert_eq!(all, format!("{value:.digits$}"));
        assert_eq!(all.parse::<f64>().unwrap(), value, "{all}");
        for digits in 0..12 {
            assert_eq!(shown(Some(digits)), format!("{value:.digits$}"));
        }
        let expected = [
            format!("{value:+014.3}"),
            format!("{value:>14.2}"),
            format!("{value:*<14.1}"),
        ];
        assert_eq!(padded, expected);
    }

    fn check<const FRAC: u32>(raw: i32) {
        let x = QValue::<i32, FRAC>::from_raw(raw);
        as_f64_prints(
            &|digits| digits.map_or(format!("{x}"), |digits| format!("{x:.digits$}")),
            [
                format!("{x:+014.3}"),
                format!("{x:>14.2}"),
                format!("{x:*<14.1}"),
            ],
            x.to_f64(),
        );
    }

    #[test]
    fn values_print_as_the_f64_that_holds_them() {
        let mut word = 1u32;
        let edges = [
            0,
            1,
            -1,
            2,
            -2,
            255,
            256,
            -256,
            i32::MIN,
            i32::MIN + 1,
            i32::MAX,
        ];
        let random = core::iter::repeat_with(|| {
            word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            word as i32 >> (word >> 27)
        });
        for raw in edges.into_iter().chain(random.take(2000)) {
            check::<1>(raw);
            check::<8>(raw);
            check::<16>(raw);
            check::<20>(raw);
            check::<30>(raw);
            check::<31>(raw);
        }
    }

    #[test]
    fn from_f64_gives_the_nearest_value() {
        for raw in -600i32..=600 {
            for part in [-0.5, -0.49, -0.1, 0.0, 0.1, 0.49, 0.5] {
                let scaled = f64::from(raw) + part;
                let nearest = QValue::<i32, 8>::from_f64(scaled / 256.0).raw();
                assert_eq!(nearest, scaled.round() as i32, "{scaled}");
                let cut = QValueRoundUp::<i32, 8>::from_f64_trunc(scaled / 256.0).raw();
                assert_eq!(cut, scaled as i32, "{scaled}");
            }
        }
        let ends = [1e300, 127.999, -128.1, f64::NEG_INFINITY, f64::NAN, 127.997];
        assert_eq!(
            ends.map(|x| Q8_8::from_f64(x).raw()),
            [i16::MAX, i16::MAX, i16::MIN, i16::MIN, 0, 32767]
        );
    }

    #[test]
    fn every_digit_and_the_other_types() {
        let largest = Q16_16::from_raw(i32::MAX);
        assert_eq!(largest.to_string(), "32767.9999847412109375");
        assert_eq!(format!("{largest:.2}"), "32768.00");
        assert_eq!(format!("{:.1}", Q8_8::from_f64(9.97)), "10.0");
        assert_eq!(format!("{:.0}", Q8_8::from_raw(-1)), "-0");
        assert_eq!(QValueRoundUp::<i16, 8>::from_raw(-384).to_string(), "-1.5");
        assert_eq!(Saturating(Q8_8::from_int(3)).to_string(), "3");
        assert_eq!(
            format!(
                "{:?} {:?}",
                Q8_8::from_raw(384),
                QValueRoundUp::<i16, 8>::from_raw(-1)
            ),
            "QValue(1.5) QValueRoundUp(-0.00390625)"
        );
        assert_eq!(
            format!("{:?}", Saturating(Q8_8::ONE)),
            "Saturating(QValue(1))"
        );
    }
}
