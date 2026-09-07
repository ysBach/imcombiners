//! Along-axis-0 combine adapters.
//!
//! The generic reduction algorithms live in the companion `reducers` crate.
//! This module keeps imcombiners' small API-specific layer: method parsing,
//! ndarray shape conversion, finite-only policy, and weighted output casting.
//! Inputs must be C-contiguous; other layouts panic instead of mixing pixels.

use ndarray::{Array2, Array3, ArrayView3};
use reducers::axis;
use reducers::reducers_1d::{Kind, Number};
use reducers::{Float, ScanPolicy};

/// Combine method selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineKind {
    Mean,
    Median,
    LMedian,
    Sum,
    Min,
    Max,
    Variance,
    NanAverage,
}

impl CombineKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mean" | "average" | "avg" => Some(Self::Mean),
            "median" | "med" | "medi" => Some(Self::Median),
            "lmedian" | "lmed" | "lmd" => Some(Self::LMedian),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "variance" | "var" => Some(Self::Variance),
            _ => None,
        }
    }

    fn reducers_kind(self) -> Option<Kind> {
        match self {
            Self::Mean => Some(Kind::Mean),
            Self::Median => Some(Kind::Median),
            Self::LMedian => Some(Kind::LMedian),
            Self::Sum => Some(Kind::Sum),
            Self::Min => Some(Kind::Min),
            Self::Max => Some(Kind::Max),
            Self::Variance => Some(Kind::Var),
            Self::NanAverage => None,
        }
    }
}

fn axis0_shape<T>(arr: &ArrayView3<T>) -> (usize, usize, usize, usize) {
    let (n, h, w) = (arr.shape()[0], arr.shape()[1], arr.shape()[2]);
    (n, h, w, h * w)
}

fn contiguous_data<'a, T>(arr: &'a ArrayView3<T>, name: &str) -> &'a [T] {
    // Reducers interprets the slice as row-major (N, H*W).
    arr.as_slice()
        .unwrap_or_else(|| panic!("{name} requires contiguous C-order arrays"))
}

fn array2_from_vec<T>(h: usize, w: usize, values: Vec<T>) -> Array2<T> {
    Array2::from_shape_vec((h, w), values).expect("reducers axis output has H*W elements")
}

/// Combine `arr` (N, H, W) along axis 0 with imcombiners finite-only semantics.
///
/// For `NanAverage`, `weights` must be `Some(slice of length N)`. Otherwise it is ignored.
pub fn combine_axis0<T: Float>(
    arr: &ArrayView3<T>,
    kind: CombineKind,
    weights: Option<&[f64]>,
    ddof: usize,
) -> Array2<T> {
    let (n, h, w, outer) = axis0_shape(arr);

    let data = contiguous_data(arr, "combine kernel");

    if matches!(kind, CombineKind::NanAverage) {
        let weights = weights.expect("nanaverage requires weights");
        assert_eq!(weights.len(), n, "weights length must equal stack size N");
        let weighted =
            axis::weighted_axis0(data, weights, true, n, outer, ScanPolicy::SkipNonFinite);
        let values = weighted.values.into_iter().map(T::from_f64).collect();
        return array2_from_vec(h, w, values);
    }

    let reducers_kind = kind
        .reducers_kind()
        .expect("non-weighted combine kind has reducers mapping");
    let values = axis::reduce_axis0(
        data,
        n,
        outer,
        reducers_kind,
        ddof,
        ScanPolicy::SkipNonFinite,
    );
    array2_from_vec(h, w, values)
}

/// Return finite-only `(variance, mean)` along axis 0 in the input dtype.
pub fn variance_mean_axis0<T: Float>(arr: &ArrayView3<T>, ddof: usize) -> (Array2<T>, Array2<T>) {
    let (n, h, w, outer) = axis0_shape(arr);
    let data = contiguous_data(arr, "variance kernel");
    let (vars, means) = axis::variance_mean_axis0(data, n, outer, ddof, ScanPolicy::SkipNonFinite);
    (array2_from_vec(h, w, vars), array2_from_vec(h, w, means))
}

/// Return finite-only percentiles along axis 0 in the input dtype.
///
/// The result shape is `(H, W, Q)` so each output pixel owns one contiguous
/// percentile vector. This Rust adapter retains that layout; Python callers
/// use reducers directly with its NumPy-compatible leading percentile axis.
pub fn percentiles_axis0<T: Float>(arr: &ArrayView3<T>, qs: &[f64]) -> Array3<T> {
    let (n, h, w, outer) = axis0_shape(arr);
    let nq = qs.len();
    let data = contiguous_data(arr, "percentile kernel");

    let values = axis::percentiles_axis0(data, n, outer, qs, ScanPolicy::SkipNonFinite);
    // Reducers returns (Q, H*W); preserve imcombiners' contiguous (H, W, Q).
    Array3::from_shape_fn((h, w, nq), |(y, x, q)| {
        T::from_f64(values[q * outer + y * w + x])
    })
}

pub fn lmedian_axis0_ord<T>(arr: &ArrayView3<T>) -> Array2<T>
where
    T: Copy + Number,
{
    let (n, h, w, outer) = axis0_shape(arr);
    let data = contiguous_data(arr, "lmedian kernel");
    let values = axis::reduce_axis0_number_exact(data, n, outer, Kind::LMedian);
    array2_from_vec(h, w, values)
}

#[cfg(test)]
mod tests {
    use super::{combine_axis0, CombineKind};
    use ndarray::Array3;

    #[test]
    fn median_preserves_finite_extremes_after_filtering_nonfinite_samples() {
        for value in [f64::MAX, -f64::MAX] {
            let stack =
                Array3::from_shape_vec((4, 1, 1), vec![value, f64::NAN, value, f64::INFINITY])
                    .unwrap();
            let result = combine_axis0(&stack.view(), CombineKind::Median, None, 0);
            assert_eq!(result[[0, 0]], value);
        }
    }

    #[test]
    fn lower_median_selects_negative_zero_independent_of_input_order() {
        for values in [vec![0.0_f64, -0.0], vec![-0.0_f64, 0.0]] {
            let stack = Array3::from_shape_vec((2, 1, 1), values).unwrap();
            let result = combine_axis0(&stack.view(), CombineKind::LMedian, None, 0);
            assert_eq!(result[[0, 0]].to_bits(), (-0.0_f64).to_bits());
        }
    }
}
