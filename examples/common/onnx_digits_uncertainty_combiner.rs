//! Fitted by tinymind-rs tools/uncertainty/tinymind_uncertainty.py. Pass to
//! `QTemporalUncertainty::set_combiner(UNCERTAINTY_WEIGHTS, UNCERTAINTY_BIAS)`.

/// Q12 weights for disagreement, drift, flips, confidence.
pub const UNCERTAINTY_WEIGHTS: [i32; 4] = [-871, -73002, 9144, 153874];
/// Q12 bias.
pub const UNCERTAINTY_BIAS: i32 = -156592;
