use crate::int8::{QFomoDecoder, QFomoDetection, QFomoWorkspace};

/// The FOMO decoder never panics on a 2 x 2 grid of three classes for any
/// scores, threshold, minimum group size and connectivity, and what it
/// returns is well formed: at most `MAX` detections, strongest first, each
/// of a foreground class, 1 to 4 cells, a centroid inside the grid and a
/// score at least the threshold.
#[kani::proof]
#[kani::unwind(6)]
fn fomo_decoder_never_panics() {
    let scores: [[[i8; 3]; 2]; 2] = kani::any();
    let decoder = QFomoDecoder::<2, 2, 3, 2> {
        threshold: kani::any(),
        min_cells: kani::any(),
        connect_diagonals: kani::any(),
    };
    let mut found = [QFomoDetection::default(); 2];
    let mut work = QFomoWorkspace::new();
    let n = decoder.decode(&scores, &mut found, &mut work);
    assert!(n <= 2);
    for d in &found[..n] {
        assert!(d.class_index == 1 || d.class_index == 2);
        assert!(d.cells >= 1 && d.cells <= 4 && d.cells >= decoder.min_cells);
        assert!(d.y < 512 && d.x < 512);
        assert!(d.score >= decoder.threshold);
    }
    if n == 2 {
        assert!(found[0].score >= found[1].score);
    }
}
