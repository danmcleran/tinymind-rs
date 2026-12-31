//! The error of the calibration functions.

use core::fmt;

/// Why a calibration function refused its arguments: the argument, its value and what
/// it has to be. Printed, and shown by `unwrap`, it names all three.
///
/// ```
/// use tinymind::int8::calibration::build_requantizer;
///
/// let error = build_requantizer(0.5, 0.25, 0.0, 0, -128, 127).unwrap_err();
/// assert_eq!(error.argument(), "output_scale");
/// assert_eq!(error.to_string(), "output_scale is 0, but must be finite and above zero");
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationError {
    argument: &'static str,
    value: f64,
    must_be: &'static str,
}

impl CalibrationError {
    pub(crate) const fn new(argument: &'static str, value: f64, must_be: &'static str) -> Self {
        Self {
            argument,
            value,
            must_be,
        }
    }

    /// What was refused: an argument or a field of one, by its name; `"input scale"` for
    /// the scale of an `input` that is a `(scale, zero_point)` pair; or a value computed
    /// from the arguments, such as `"the range's scale"`, when each of them is usable.
    pub const fn argument(&self) -> &'static str {
        self.argument
    }

    /// The value it had. For an array, the first value that was refused.
    pub const fn value(&self) -> f64 {
        self.value
    }
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            argument,
            value,
            must_be,
        } = self;
        write!(f, "{argument} is {value}, but must be {must_be}")
    }
}

impl core::error::Error for CalibrationError {}

/// For `?` in a program whose functions return [`std::io::Result`].
impl From<CalibrationError> for std::io::Error {
    fn from(error: CalibrationError) -> Self {
        Self::new(std::io::ErrorKind::InvalidInput, error)
    }
}

/// An error for the first of `values` that is not finite.
pub(crate) fn check_finite<T: Copy + Into<f64>>(
    argument: &'static str,
    values: &[T],
) -> Result<(), CalibrationError> {
    match values.iter().find(|&&v| !v.into().is_finite()) {
        Some(&v) => Err(CalibrationError::new(argument, v.into(), "finite")),
        None => Ok(()),
    }
}

/// An error for the first of `scales` that cannot be the step of a grid: one that is not
/// finite and above zero.
pub(crate) fn check_scales<T: Copy + Into<f64>>(
    argument: &'static str,
    scales: &[T],
) -> Result<(), CalibrationError> {
    match scales.iter().find(|&&s| !usable(s)) {
        Some(&s) => Err(CalibrationError::new(
            argument,
            s.into(),
            "finite and above zero",
        )),
        None => Ok(()),
    }
}

/// [`check_scales`] for one scale.
pub(crate) fn check_scale(
    argument: &'static str,
    scale: impl Copy + Into<f64>,
) -> Result<(), CalibrationError> {
    check_scales(argument, &[scale])
}

/// An error unless `qmin` is at most `qmax`.
pub(crate) fn check_range<T: PartialOrd + Into<f64>>(
    qmin: T,
    qmax: T,
) -> Result<(), CalibrationError> {
    if qmin <= qmax {
        Ok(())
    } else {
        Err(CalibrationError::new("qmin", qmin.into(), "at most qmax"))
    }
}

/// Whether `scale` can be the step of a grid: finite and above zero.
pub(crate) fn usable(scale: impl Into<f64>) -> bool {
    let scale = scale.into();
    scale > 0.0 && scale.is_finite()
}
