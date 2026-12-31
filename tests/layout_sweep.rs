// tinymind (C++) v24.0's TFLite layout layers: QTranspose, QResizeNearest2D,
// QResizeBilinear2D and QBatchMatMul. tests/golden/layout/stdout.txt is the
// output of scripts/cpp/layout_sweep.cpp, which draws the same tables, inputs
// and parameters from the same generator, in the same order;
// scripts/compare-with-cpp.sh rebuilds it and checks the golden is current.
// See that program for what the cases cover.

mod common;

use std::collections::HashSet;
use std::fmt::Write as _;

use tinymind::int8::{QBatchMatMul, QResizeBilinear2D, QResizeNearest2D, QTranspose, Requantizer};

struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn draw(&mut self, n: u32) -> u32 {
        (self.next_u32() >> 8) % n
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.draw((hi - lo + 1) as u32) as i32
    }
    fn i8(&mut self) -> i8 {
        self.range(-128, 127) as i8
    }
    fn multiplier(&mut self) -> i32 {
        ((1u32 << 30) + (self.draw(1 << 24) << 6)) as i32
    }
    fn fill(&mut self, x: &mut [i8]) {
        for v in x {
            *v = self.i8();
        }
    }
}

fn fnv(v: &[i8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in v {
        h ^= u32::from(b as u8);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

struct Sweep {
    rng: Rng,
    out: String,
    /// Distinct output values per kind of layer, so a sweep whose outputs
    /// collapsed (saturated, or all one value) cannot pass unnoticed.
    seen: [HashSet<i8>; 3],
}

impl Sweep {
    fn transpose<
        const D0: usize,
        const D1: usize,
        const D2: usize,
        const D3: usize,
        const P0: usize,
        const P1: usize,
        const P2: usize,
        const P3: usize,
        const N: usize,
    >(
        &mut self,
    ) {
        let mut x = [0i8; N];
        self.rng.fill(&mut x);
        let mut y = [0x55i8; N];
        QTranspose::<D0, D1, D2, D3, P0, P1, P2, P3>.forward(&x, &mut y);
        writeln!(
            self.out,
            "transpose {D0}x{D1}x{D2}x{D3} perm={P0}{P1}{P2}{P3} hash=0x{:08X}",
            fnv(&y)
        )
        .unwrap();
    }

    fn nearest<const H: usize, const W: usize, const C: usize, const OH: usize, const OW: usize>(
        &mut self,
    ) {
        let mut x = [[[0i8; C]; W]; H];
        self.rng.fill(x.as_flattened_mut().as_flattened_mut());
        let mut rows = [0u16; OH];
        for r in &mut rows {
            *r = self.rng.draw(H as u32) as u16;
        }
        let mut columns = [0u16; OW];
        for c in &mut columns {
            *c = self.rng.draw(W as u32) as u16;
        }
        let mut y = [[[0x55i8; C]; OW]; OH];
        QResizeNearest2D {
            rows: &rows,
            columns: &columns,
        }
        .forward(&x, &mut y);
        let flat = y.as_flattened().as_flattened();
        self.seen[0].extend(flat);
        writeln!(
            self.out,
            "nearest {H}x{W}x{C} -> {OH}x{OW} hash=0x{:08X}",
            fnv(flat)
        )
        .unwrap();
    }

    fn bilinear<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
        const ALIGN: bool,
        const HALF: bool,
    >(
        &mut self,
    ) {
        let mut x = [[[0i8; C]; W]; H];
        self.rng.fill(x.as_flattened_mut().as_flattened_mut());
        let mut y = [[[0x55i8; C]; OW]; OH];
        QResizeBilinear2D::<ALIGN, HALF>.forward(&x, &mut y);
        let flat = y.as_flattened().as_flattened();
        self.seen[1].extend(flat);
        writeln!(
            self.out,
            "bilinear {H}x{W}x{C} -> {OH}x{OW} align={} half={} hash=0x{:08X}",
            u8::from(ALIGN),
            u8::from(HALF),
            fnv(flat)
        )
        .unwrap();
    }

    fn bilinears<
        const H: usize,
        const W: usize,
        const C: usize,
        const OH: usize,
        const OW: usize,
    >(
        &mut self,
    ) {
        self.bilinear::<H, W, C, OH, OW, false, false>();
        self.bilinear::<H, W, C, OH, OW, true, false>();
        self.bilinear::<H, W, C, OH, OW, false, true>();
    }

    /// `lhs` is `[LB][LO][LI]`, `rhs` `[RB][RO][RI]`, as `ADJ_X` / `ADJ_Y`
    /// lay them out; `bcast` the C++ case's broadcast flags (printed).
    #[allow(clippy::too_many_arguments)]
    fn matmul<
        const ADJ_X: bool,
        const ADJ_Y: bool,
        const LB: usize,
        const LO: usize,
        const LI: usize,
        const RB: usize,
        const RO: usize,
        const RI: usize,
        const B: usize,
        const M: usize,
        const N: usize,
    >(
        &mut self,
        bcast: (bool, bool),
    ) {
        let k = if ADJ_X { LO } else { LI };
        let lhs_zero_point = self.rng.i8();
        let rhs_zero_point = self.rng.i8();
        let multiplier = self.rng.multiplier();
        let bits: i32 = (0..).find(|&b| (1usize << b) >= k).unwrap_or(0);
        let shift = 7 + bits + self.rng.range(-1, 1);
        let zero_point = self.rng.i8();
        let (qmin, qmax) = if self.rng.draw(2) == 0 {
            (-128, 127)
        } else {
            let qmin = self.rng.i8();
            (qmin, self.rng.i8())
        };
        let layer = QBatchMatMul::<ADJ_X, ADJ_Y> {
            lhs_zero_point,
            rhs_zero_point,
            output_requantizer: Requantizer {
                multiplier,
                shift,
                zero_point,
                qmin,
                qmax,
            },
        };
        let mut lhs = [[[0i8; LI]; LO]; LB];
        self.rng.fill(lhs.as_flattened_mut().as_flattened_mut());
        let mut rhs = [[[0i8; RI]; RO]; RB];
        self.rng.fill(rhs.as_flattened_mut().as_flattened_mut());
        let mut y = [[[0x55i8; N]; M]; B];
        layer.forward(&lhs, &rhs, &mut y);
        let flat = y.as_flattened().as_flattened();
        self.seen[2].extend(flat);
        writeln!(
            self.out,
            "matmul b={B} m={M} k={k} n={N} adj={}{} bcast={}{} hash=0x{:08X}",
            u8::from(ADJ_X),
            u8::from(ADJ_Y),
            u8::from(bcast.0),
            u8::from(bcast.1),
            fnv(flat)
        )
        .unwrap();
    }
}

macro_rules! transposes {
    ($s:ident, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        transposes!(@ $s, $d0, $d1, $d2, $d3,
            (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
            (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
            (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
            (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0))
    };
    (@ $s:ident, $d0:literal, $d1:literal, $d2:literal, $d3:literal,
     $(($p0:literal, $p1:literal, $p2:literal, $p3:literal)),*) => {
        $($s.transpose::<$d0, $d1, $d2, $d3, $p0, $p1, $p2, $p3, { $d0 * $d1 * $d2 * $d3 }>();)*
    };
}

fn sweep() -> Sweep {
    let mut s = Sweep {
        rng: Rng(0x5EED_0026),
        out: String::new(),
        seen: Default::default(),
    };
    transposes!(s, 2, 3, 4, 5);
    transposes!(s, 1, 3, 1, 7);

    for _ in 0..3 {
        s.nearest::<4, 5, 3, 7, 2>();
        s.nearest::<1, 1, 2, 3, 4>();
        s.nearest::<6, 6, 1, 6, 6>();
        s.nearest::<9, 4, 4, 3, 8>();
    }

    s.bilinears::<4, 5, 3, 8, 10>();
    s.bilinears::<26, 6, 3, 22, 9>();
    s.bilinears::<13, 11, 2, 26, 22>();
    s.bilinears::<12, 10, 4, 5, 4>();
    s.bilinears::<5, 7, 1, 1, 1>();
    s.bilinears::<1, 1, 3, 4, 5>();
    s.bilinears::<3, 4, 2, 7, 11>();
    // The last output row and column put the lower tap past the input.
    s.bilinear::<2, 2, 2, 65, 65, false, false>();

    for _ in 0..2 {
        // (b, m, k, n): lhs [LB][M][K] or [LB][K][M], rhs [RB][K][N] or [RB][N][K].
        s.matmul::<false, false, 2, 3, 4, 2, 4, 5, 2, 3, 5>((false, false));
        s.matmul::<true, false, 2, 4, 3, 2, 4, 5, 2, 3, 5>((false, false));
        s.matmul::<false, true, 2, 3, 4, 2, 5, 4, 2, 3, 5>((false, false));
        s.matmul::<true, true, 2, 4, 3, 2, 5, 4, 2, 3, 5>((false, false));
        s.matmul::<false, false, 1, 2, 7, 3, 7, 1, 3, 2, 1>((true, false));
        s.matmul::<false, true, 4, 5, 3, 1, 2, 3, 4, 5, 2>((false, true));
        s.matmul::<true, false, 1, 6, 4, 3, 6, 3, 3, 4, 3>((true, false));
        s.matmul::<false, false, 1, 1, 1, 1, 1, 1, 1, 1, 1>((false, false));
        s.matmul::<false, true, 2, 16, 64, 2, 8, 64, 2, 16, 8>((false, false));
        s.matmul::<false, false, 1, 7, 300, 1, 300, 5, 1, 7, 5>((false, true));
    }

    s
}

#[test]
fn layout_layers_match_the_cpp_sweep() {
    let s = sweep();
    let golden = std::fs::read("tests/golden/layout/stdout.txt").unwrap();
    common::assert_same("layout stdout.txt", s.out.as_bytes(), &golden);
    // Matrix products on random narrow output ranges saturate by design.
    for (name, min, seen) in [
        ("nearest", 100, &s.seen[0]),
        ("bilinear", 200, &s.seen[1]),
        ("matmul", 150, &s.seen[2]),
    ] {
        assert!(
            seen.len() > min,
            "{name} outputs took only {} values",
            seen.len()
        );
    }
}
