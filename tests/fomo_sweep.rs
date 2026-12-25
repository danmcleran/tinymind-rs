// tinymind (C++) v25.0's FOMO centroid decoder, QFomoDecoder.
// tests/golden/fomo/stdout.txt is the output of scripts/cpp/fomo_sweep.cpp,
// which draws the same score maps and settings from the same generator, in
// the same order; scripts/compare-with-cpp.sh rebuilds it and checks the
// golden is current. See that program for what the cases cover.

mod common;

use std::fmt::Write as _;

use tinymind::int8::{QFomoDecoder, QFomoDetection, QFomoWorkspace, fomo_to_pixels};

struct Rng(u32);

impl Rng {
    fn draw(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
}

const TIES: [i8; 5] = [-128, -1, 0, 1, 127];
const THRESHOLDS: [i8; 4] = [-128, -64, 0, 50];

fn fill_scores(rng: &mut Rng, rows: &mut [impl AsMut<[i8]>], mode: u32) {
    for row in rows {
        let row = row.as_mut();
        let classes = row.len();
        for (c, v) in row.iter_mut().enumerate() {
            *v = match mode {
                0 => rng.range(-128, 127),
                1 if c == 0 => rng.range(-40, 127),
                1 => rng.range(-128, -60),
                2 => i32::from(TIES[rng.draw(5) as usize]),
                _ if c == 0 => rng.range(-128, 127),
                _ => -128,
            } as i8;
        }
        if mode == 1 && rng.draw(100) < 30 {
            let k = 1 + rng.draw((classes - 1) as u32) as usize;
            row[k] = rng.range(-20, 127) as i8;
        }
    }
}

/// Which outcomes the sweep reached, so a sweep that stopped exercising a
/// path cannot pass unnoticed.
#[derive(Default)]
struct Reached {
    plain_centroid: bool,
    truncated: bool,
    dropped_small: bool,
    multi_cell: bool,
    tie_scores: bool,
}

fn run_case<const GH: usize, const GW: usize, const C: usize, const MAX: usize>(
    rng: &mut Rng,
    out: &mut String,
    reached: &mut Reached,
) {
    let mut scores = [[[0i8; C]; GW]; GH];
    let mut work = QFomoWorkspace::<GH, GW>::new();
    for trial in 0..12 {
        let mode = rng.draw(4);
        fill_scores(rng, scores.as_flattened_mut(), mode);
        let t = rng.draw(5);
        let threshold = if t < 4 {
            THRESHOLDS[t as usize]
        } else {
            rng.range(-128, 127) as i8
        };
        let min_cells = (1 + rng.draw(3)) as u16;
        let connect_diagonals = rng.draw(2) != 0;
        let decoder = QFomoDecoder::<GH, GW, C, MAX> {
            threshold,
            min_cells,
            connect_diagonals,
        };
        let mut found = [QFomoDetection::default(); MAX];
        let n = decoder.decode(&scores, &mut found, &mut work);
        write!(
            out,
            "fomo {GH}x{GW}x{C} max={MAX} trial={trial} mode={mode} threshold={threshold} \
             min={min_cells} diag={} count={n}",
            u8::from(connect_diagonals)
        )
        .unwrap();
        for d in &found[..n] {
            write!(
                out,
                " ({},{},{},{},{})",
                d.y, d.x, d.cells, d.class_index, d.score
            )
            .unwrap();
            reached.plain_centroid |= d.score == -128;
            reached.multi_cell |= d.cells > 1;
        }
        out.push('\n');
        reached.truncated |= n == MAX;
        reached.dropped_small |= min_cells > 1;
        reached.tie_scores |= found[..n].windows(2).any(|w| w[0].score == w[1].score);
    }
}

#[test]
fn fomo_decoder_matches_cpp_golden() {
    let mut rng = Rng(0x5EED_0028);
    let mut out = String::new();
    let mut reached = Reached::default();
    let (r, o, x) = (&mut rng, &mut out, &mut reached);
    run_case::<1, 1, 2, 1>(r, o, x);
    run_case::<3, 4, 3, 4>(r, o, x);
    run_case::<1, 30, 2, 6>(r, o, x);
    run_case::<30, 1, 3, 6>(r, o, x);
    run_case::<5, 7, 6, 3>(r, o, x);
    run_case::<8, 8, 2, 10>(r, o, x);
    run_case::<12, 16, 4, 5>(r, o, x);
    run_case::<20, 20, 3, 8>(r, o, x);
    run_case::<64, 48, 2, 10>(r, o, x);
    for k in 0u32..8 {
        let c = (k * 97) as u16;
        writeln!(out, "pixels {c} {} -> {}", k + 3, fomo_to_pixels(c, k + 3)).unwrap();
    }
    // Cells too large for a 32-bit product, then for a 32-bit result.
    for (c, cells) in [
        (65535, 70000),
        (65535, 65537),
        (255, u32::MAX),
        (256, u32::MAX),
        (65535, u32::MAX),
        (0, u32::MAX),
    ] {
        writeln!(out, "pixels {c} {cells} -> {}", fomo_to_pixels(c, cells)).unwrap();
    }

    let golden = std::fs::read("tests/golden/fomo/stdout.txt").unwrap();
    common::assert_same("fomo stdout.txt", out.as_bytes(), &golden);
    assert!(reached.plain_centroid, "no group without weight");
    assert!(reached.truncated, "no case kept only MAX detections");
    assert!(reached.dropped_small, "no case with min_cells > 1");
    assert!(reached.multi_cell, "no group of more than one cell");
    assert!(reached.tie_scores, "no two detections of equal score");
}
