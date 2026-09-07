//! Focused Rust coverage for the shared generic sigma-clipping implementation.

use _core::kernel::reject::{
    ccdclip_mean, ccdclip_mean_1d, ccdclip_median, ccdclip_median_1d, sigclip, sigclip_1d,
    sigclip_mask_1d, sigclip_mean, sigclip_mean_1d, sigclip_median, sigclip_median_1d,
    sigclip_restored_flags, CenFunc, ClipCenter, SigClipParams, StdFunc,
};
use ndarray::Array3;

fn generic_params() -> SigClipParams {
    SigClipParams {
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
    }
}

#[test]
fn generic_1d_and_3d_paths_match_for_f32_and_f64() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let values = vec![
                1.0 as $ty,
                2.0 as $ty,
                3.0 as $ty,
                4.0 as $ty,
                5.0 as $ty,
                1000.0 as $ty,
                <$ty>::NAN,
            ];
            let input_mask = vec![false, true, false, false, false, false, false];
            let stack = Array3::from_shape_vec((values.len(), 1, 1), values.clone()).unwrap();
            let stack_mask =
                Array3::from_shape_vec((values.len(), 1, 1), input_mask.clone()).unwrap();
            let params = generic_params();

            let one = sigclip_1d(&values, Some(&input_mask), &params);
            let three = sigclip(&stack.view(), Some(&stack_mask.view()), &params);
            assert_eq!(one.mask, three.mask.iter().copied().collect::<Vec<_>>());
            assert_eq!(one.nit, three.nit[[0, 0]]);
            assert_eq!(one.output_flags, three.output_flags[[0, 0]]);
            assert_eq!(one.low as f64, three.low[[0, 0]] as f64);
            assert_eq!(one.upp as f64, three.upp[[0, 0]] as f64);
            assert_eq!(one.std as f64, three.std[[0, 0]] as f64);

            assert!(one.mask[1]);
            assert!(one.mask[5]);
            assert!(one.mask[6]);

            let mean_1d = sigclip_mean_1d(&values, Some(&input_mask), &params);
            let mean_3d = sigclip_mean(&stack.view(), Some(&stack_mask.view()), &params);
            assert_eq!(mean_1d as f64, mean_3d[[0, 0]] as f64);

            let median_1d = sigclip_median_1d(&values, Some(&input_mask), &params);
            let median_3d = sigclip_median(&stack.view(), Some(&stack_mask.view()), &params);
            assert_eq!(median_1d as f64, median_3d[[0, 0]] as f64);
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn generic_threshold_equality_survives_and_asymmetry_is_directional() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let values = vec![-1.0 as $ty, 1.0 as $ty];
            let mut params = generic_params();
            params.maxiters = 1;
            params.nkeep = 0;
            params.revert_on_nkeep = false;
            params.sigma_lower = 1.0;
            params.sigma_upper = 1.0;

            // The median is zero and the variance about it is one. Strict
            // comparisons therefore retain both samples at exactly 1 sigma.
            assert_eq!(sigclip_mask_1d(&values, None, &params), vec![false, false]);

            params.sigma_lower = 0.5;
            assert_eq!(sigclip_mask_1d(&values, None, &params), vec![true, false]);

            params.sigma_lower = 1.0;
            params.sigma_upper = 0.5;
            assert_eq!(sigclip_mask_1d(&values, None, &params), vec![false, true]);
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn generic_rollbacks_preserve_input_exclusions_and_report_restored_samples() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let values = vec![0.0 as $ty, 0.0 as $ty, 0.0 as $ty, 100.0 as $ty, <$ty>::NAN];
            let input_mask = vec![true, false, false, false, false];
            let stack = Array3::from_shape_vec((values.len(), 1, 1), values.clone()).unwrap();
            let stack_mask =
                Array3::from_shape_vec((values.len(), 1, 1), input_mask.clone()).unwrap();

            let mut params = generic_params();
            params.sigma_lower = 1.0;
            params.sigma_upper = 1.0;
            params.maxiters = 1;
            params.nkeep = 4;
            params.maxrej = usize::MAX;
            params.revert_on_nkeep = true;

            let by_nkeep = sigclip_1d(&values, Some(&input_mask), &params);
            assert_eq!(by_nkeep.mask, vec![true, false, false, false, true]);
            assert_eq!(by_nkeep.nit, 1);
            assert_eq!(by_nkeep.output_flags, 5);
            assert_eq!(by_nkeep.low as f64, 0.0);
            assert_eq!(by_nkeep.upp as f64, 100.0);
            assert!(by_nkeep.std.is_finite());

            let restored = sigclip_restored_flags(&stack.view(), Some(&stack_mask.view()), &params);
            assert_eq!(
                restored.iter().copied().collect::<Vec<_>>(),
                vec![0, 0, 0, 64, 0]
            );

            params.nkeep = 0;
            params.maxrej = 0;
            let by_maxrej = sigclip_1d(&values, None, &params);
            assert_eq!(by_maxrej.mask, vec![false, false, false, false, true]);
            assert_eq!(by_maxrej.nit, 1);
            assert_eq!(by_maxrej.output_flags, 8);

            let restored_maxrej = sigclip_restored_flags(&stack.view(), None, &params);
            assert_eq!(
                restored_maxrej.iter().copied().collect::<Vec<_>>(),
                vec![0, 0, 0, 128, 0]
            );
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}

#[test]
fn ccd_path_keeps_noise_sorted_behavior_and_3d_1d_parity() {
    macro_rules! check_dtype {
        ($ty:ty) => {{
            let values = vec![10.0 as $ty, 10.0 as $ty, 10.0 as $ty, 100.0 as $ty];
            let stack = Array3::from_shape_vec((values.len(), 1, 1), values.clone()).unwrap();
            let mut params = generic_params();
            params.sigma_lower = 2.0;
            params.sigma_upper = 2.0;
            params.maxiters = 1;
            params.nkeep = 0;
            params.revert_on_nkeep = false;
            params.ccdclip = true;
            params.rdnoise_ref = 1.0;
            params.gain_ref = 1.0;

            let one = sigclip_1d(&values, None, &params);
            let three = sigclip(&stack.view(), None, &params);
            assert_eq!(one.mask, three.mask.iter().copied().collect::<Vec<_>>());
            assert_eq!(one.mask, vec![false, false, false, true]);
            assert_eq!(one.low as f64, three.low[[0, 0]] as f64);
            assert_eq!(one.upp as f64, three.upp[[0, 0]] as f64);
            assert_eq!(one.std as f64, three.std[[0, 0]] as f64);

            let mean_1d = ccdclip_mean_1d(&values, None, &params);
            let mean_3d = ccdclip_mean(&stack.view(), None, &params);
            assert_eq!(mean_1d as f64, 10.0);
            assert_eq!(mean_1d as f64, mean_3d[[0, 0]] as f64);

            let median_1d = ccdclip_median_1d(&values, None, &params);
            let median_3d = ccdclip_median(&stack.view(), None, &params);
            assert_eq!(median_1d as f64, 10.0);
            assert_eq!(median_1d as f64, median_3d[[0, 0]] as f64);
        }};
    }

    check_dtype!(f32);
    check_dtype!(f64);
}
