//! Integration coverage for the public, PyO3-independent Rust kernel API.

use _core::kernel::combine::{
    combine_axis0, lmedian_axis0_ord, percentiles_axis0, variance_mean_axis0, CombineKind,
};
use _core::kernel::mask::grow_mask;
use _core::kernel::reject::{
    sigclip, sigclip_mask, sigclip_mean, CenFunc, ClipCenter, SigClipParams, StdFunc,
};
use ndarray::{Array3, ArrayD, IxDyn};

#[test]
fn combine_axis0_uses_finite_only_semantics_for_f32_and_f64() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let stack = Array3::<$ty>::from_shape_vec(
                (4, 1, 3),
                vec![
                    1.0 as $ty,
                    <$ty>::NAN,
                    <$ty>::NAN,
                    3.0 as $ty,
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                    5.0 as $ty,
                    7.0 as $ty,
                    <$ty>::NAN,
                    7.0 as $ty,
                    9.0 as $ty,
                    <$ty>::INFINITY,
                ],
            )
            .unwrap();

            let mean = combine_axis0(&stack.view(), CombineKind::Mean, None, 0);
            let median = combine_axis0(&stack.view(), CombineKind::Median, None, 0);
            assert_eq!(mean[[0, 0]] as f64, 4.0);
            assert_eq!(mean[[0, 1]] as f64, 8.0);
            assert_eq!(median[[0, 0]] as f64, 4.0);
            assert_eq!(median[[0, 1]] as f64, 8.0);
            assert!(mean[[0, 2]].is_nan());
            assert!(median[[0, 2]].is_nan());
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn empty_float_stack_combines_to_nan() {
    let empty = Array3::<f64>::from_shape_vec((0, 1, 1), Vec::new()).unwrap();
    assert!(combine_axis0(&empty.view(), CombineKind::Mean, None, 0)[[0, 0]].is_nan());
    assert!(combine_axis0(&empty.view(), CombineKind::Median, None, 0)[[0, 0]].is_nan());
}

#[test]
#[should_panic(expected = "combine kernel requires contiguous C-order arrays")]
fn combine_axis0_rejects_fortran_order_views() {
    let stack = Array3::from_shape_vec((2, 2, 2), (0..8).map(f64::from).collect()).unwrap();
    let fortran = stack.view().permuted_axes([2, 1, 0]);
    assert!(fortran.as_slice_memory_order().is_some());
    assert!(!fortran.is_standard_layout());
    combine_axis0(&fortran, CombineKind::Mean, None, 0);
}

#[test]
fn integer_lower_median_preserves_values_beyond_f64_precision() {
    let base = 1_i64 << 53;
    let stack = Array3::from_shape_vec(
        (4, 1, 2),
        vec![
            base + 1,
            base + 2,
            base + 3,
            base + 4,
            base + 5,
            base + 6,
            base + 7,
            base + 8,
        ],
    )
    .unwrap();

    let result = lmedian_axis0_ord(&stack.view());
    assert_eq!(result[[0, 0]], base + 3);
    assert_eq!(result[[0, 1]], base + 4);
}

#[test]
fn percentiles_preserve_pixel_layout_query_order_and_float_dtype() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let stack = Array3::<$ty>::from_shape_vec(
                (4, 1, 3),
                vec![
                    1.0 as $ty,
                    <$ty>::NAN,
                    <$ty>::NAN,
                    3.0 as $ty,
                    2.0 as $ty,
                    <$ty>::INFINITY,
                    5.0 as $ty,
                    <$ty>::INFINITY,
                    <$ty>::NAN,
                    9.0 as $ty,
                    6.0 as $ty,
                    <$ty>::NEG_INFINITY,
                ],
            )
            .unwrap();

            let out: Array3<$ty> = percentiles_axis0(&stack.view(), &[100.0, 0.0, 50.0, 25.0]);
            assert_eq!(out.shape(), &[1, 3, 4]);
            assert!(out.is_standard_layout());
            let values = out.as_slice().unwrap();
            assert_eq!(
                &values[..4],
                &[9.0 as $ty, 1.0 as $ty, 4.0 as $ty, 2.5 as $ty]
            );
            assert_eq!(
                &values[4..8],
                &[6.0 as $ty, 2.0 as $ty, 4.0 as $ty, 3.0 as $ty]
            );
            assert!(values[8..].iter().all(|value| value.is_nan()));

            let empty: Array3<$ty> = percentiles_axis0(&stack.view(), &[]);
            assert_eq!(empty.shape(), &[1, 3, 0]);
            assert!(empty.is_empty());
            assert!(empty.is_standard_layout());
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn paired_variance_mean_preserves_mean_when_variance_is_undefined() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let stack = Array3::<$ty>::from_shape_vec(
                (3, 1, 3),
                vec![
                    1.0 as $ty,
                    <$ty>::NAN,
                    <$ty>::NAN,
                    3.0 as $ty,
                    2.0 as $ty,
                    <$ty>::INFINITY,
                    5.0 as $ty,
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                ],
            )
            .unwrap();

            let (variance, mean) = variance_mean_axis0(&stack.view(), 1);
            assert_eq!(variance.shape(), &[1, 3]);
            assert_eq!(mean.shape(), &[1, 3]);
            assert!(variance.is_standard_layout());
            assert!(mean.is_standard_layout());
            assert_eq!(variance[[0, 0]], 4.0 as $ty);
            assert_eq!(mean[[0, 0]], 3.0 as $ty);
            assert!(variance[[0, 1]].is_nan());
            assert_eq!(mean[[0, 1]], 2.0 as $ty);
            assert!(variance[[0, 2]].is_nan());
            assert!(mean[[0, 2]].is_nan());

            let empty = Array3::<$ty>::from_shape_vec((0, 1, 2), Vec::new()).unwrap();
            let (variance, mean) = variance_mean_axis0(&empty.view(), 0);
            assert_eq!(variance.shape(), &[1, 2]);
            assert_eq!(mean.shape(), &[1, 2]);
            assert!(variance.iter().all(|value| value.is_nan()));
            assert!(mean.iter().all(|value| value.is_nan()));
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn sigclip_preserves_masks_across_columns_and_matches_fused_combine() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let stack = Array3::<$ty>::from_shape_vec(
                (5, 2, 2),
                vec![
                    1.0 as $ty,
                    10.0 as $ty,
                    20.0 as $ty,
                    30.0 as $ty, // plane 0
                    2.0 as $ty,
                    11.0 as $ty,
                    21.0 as $ty,
                    31.0 as $ty, // plane 1
                    3.0 as $ty,
                    12.0 as $ty,
                    22.0 as $ty,
                    32.0 as $ty, // plane 2
                    100.0 as $ty,
                    <$ty>::NAN,
                    23.0 as $ty,
                    33.0 as $ty, // plane 3
                    4.0 as $ty,
                    14.0 as $ty,
                    24.0 as $ty,
                    300.0 as $ty, // plane 4
                ],
            )
            .unwrap();
            let mut input_mask = Array3::from_elem((5, 2, 2), false);
            input_mask[[1, 0, 1]] = true;

            let params = SigClipParams {
                sigma_lower: 2.0,
                sigma_upper: 2.0,
                maxiters: 5,
                ddof: 0,
                nkeep: 1,
                maxrej: usize::MAX,
                cenfunc: CenFunc::Median,
                clip_cen: ClipCenter::Median,
                stdfunc: StdFunc::Std,
                revert_on_nkeep: true,
                ccdclip: false,
                rdnoise_ref: 0.0,
                snoise_ref: 0.0,
                scales: Vec::new(),
                zeros: Vec::new(),
                gain_ref: 1.0,
            };

            let diagnostic = sigclip(&stack.view(), Some(&input_mask.view()), &params);
            let mask_only = sigclip_mask(&stack.view(), Some(&input_mask.view()), &params);
            assert_eq!(diagnostic.mask, mask_only);

            // The first and last columns each reject one outlier, while the
            // middle columns have different finite/input-masked counts.
            assert!(diagnostic.mask[[3, 0, 0]]);
            assert!(diagnostic.mask[[4, 1, 1]]);
            assert!(diagnostic.mask[[3, 0, 1]]); // NaN is always masked.
            assert!(diagnostic.mask[[1, 0, 1]]); // Input masks survive clipping.
            assert_eq!(diagnostic.mask.shape(), &[5, 2, 2]);
            assert_eq!(diagnostic.low.shape(), &[2, 2]);
            assert_eq!(diagnostic.upp.shape(), &[2, 2]);
            assert_eq!(diagnostic.nit.shape(), &[2, 2]);
            assert_eq!(diagnostic.output_flags.shape(), &[2, 2]);

            let fused = sigclip_mean(&stack.view(), Some(&input_mask.view()), &params);
            let mut retained = stack.clone();
            for (value, rejected) in retained.iter_mut().zip(diagnostic.mask.iter()) {
                if *rejected {
                    *value = <$ty>::NAN;
                }
            }
            let expected = combine_axis0(&retained.view(), CombineKind::Mean, None, 0);
            assert_eq!(fused, expected);
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn grow_mask_preserves_spatial_geometry_and_separate_frames() {
    let mut mask = ArrayD::from_elem(IxDyn(&[2, 3, 3, 3]), false);
    mask[IxDyn(&[0, 1, 1, 1])] = true;
    let grown = grow_mask(&mask.view(), 1.0).unwrap();
    assert_eq!(grown.shape(), mask.shape());
    assert!(grown.is_standard_layout());
    for (index, &value) in grown.indexed_iter() {
        let distance = (1..4)
            .map(|axis| (index[axis] as i32 - 1).pow(2))
            .sum::<i32>();
        assert_eq!(value, index[0] == 0 && distance <= 1);
    }
}

#[test]
fn grow_mask_rejects_fortran_order_views() {
    let mask = Array3::from_elem((2, 2, 2), false);
    let fortran = mask.view().permuted_axes([2, 1, 0]).into_dyn();
    assert!(fortran.as_slice_memory_order().is_some());
    assert!(!fortran.is_standard_layout());
    assert_eq!(
        grow_mask(&fortran, 1.0).unwrap_err(),
        "grow mask must be C-contiguous"
    );
}
