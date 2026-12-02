# Changelog

All notable changes to `imcombiners`. This project follows [Semantic Versioning](https://semver.org).

For details, examples and migration notes, see [CHANGELOG_FULL.md](https://github.com/ysBach/imcombiners/blob/main/CHANGELOG_FULL.md).

## [0.1.3] — 2026-12-02

### Breaking
* CCD clipping in `Combiner` and `ndcombine` always uses the applied zeros and scales in
  its noise model. Results can change for zero-only offsets and for equal scales. Use
  `CcdClip(sigscale=0.1)` for IRAF's gate.
* Growth (`grow`) dilates only the samples that the rejection algorithm removed. Input
  masks, thresholds and non-finite samples no longer remove valid neighbours.

### Changed
* Require reducers 0.5.0 or later.
* Declare BSD-3-Clause in the Python and Rust package metadata.
* `ndcombine` and `Combiner.reject` no longer copy full stack-shaped masks.

### Fixed
* `ndcombine` with 3 or more spatial axes grows rejections on the original spatial axes.

## [0.1.2] — 2026-11-12

### Breaking
* Summation order changes the rounding of selected reductions. For `[1e16, 1, -1e16, 1, 1]`,
  MinMax mean with no rejection changes from `0.0` to `0.6`.
* Rust reduction and mask-growth adapters reject Fortran-order views instead of misreading them.
* Use `diagnostics="simple"` or `"full"` instead of the removed `full=` alias.
* Remove the generic kernel aliases. Use `reducers` for generic reductions, and `Combiner`
  or `ndcombine` for image stacks.
* Direct CCD clipping uses per-image `scales` and `zeros` instead of scalar
  `scale_ref`/`zero_ref`. Incorrect previous CCD results can change.
* PClip uses a scalar signed rank offset. It does not support tuple percentile windows.

### Changed
* Require `reducers>=0.4.0` and `astro-ndslice>=0.4`.
* Update Rust dependencies to PyO3 0.29, numpy 0.29 and ndarray 0.17. Rust builds use
  the published `reducers 0.4.0` crate, not a `../reducers` checkout.

### Fixed
* Use the stable variance and overflow-safe median of reducers in rejection. MAD clipping
  ignores `ddof`.
* Fix CCD clipping for non-default gain, sensitivity noise and per-image scale/zero
  vectors, including IRAF's sorted-tail behavior.
* Plain normalization statistics skip NaN and infinities. `zero="mean"` on `[1, inf]` and
  `zero="median"` on `[1e308, 1e308]` no longer fail.
* Sigma-clipped normalization keeps earlier rejections. At zero spread, it runs the
  residual test instead of stopping early.
* Scale-only normalization, such as `zero=None, scale=[1, 2]`, no longer copies the full stack.

## [0.1.1] — 2026-06-01

### Breaking
* `pclip` follows IRAF `imcombine` pclip semantics. `PClip`, `kernels.pclip` and
  `ndcombine(..., reject="pclip")` do not accept tuple `frac` values, and masks can differ.

### Added
* Rust core with NaN-aware, parallel `mean`, `median`, `lmedian`, `sum`, `min`, `max`,
  `variance` and `weighted_average` along axis 0.
* Three Python APIs: the `Combiner` class (recommended), `imcombiners.kernels` functions
  and `ndcombine(...)`.
* Rejection specs `SigClip`, `CcdClip`, `LinearClip`, `MinMaxClip` and `PClip`, with
  IRAF-style `nkeep` and `maxrej` limits and bit-coded `output_flags` diagnostics.
* `lmedian` keeps accepted integer dtypes.
* `place_into_padded(...)` places images at integer-pixel `(dy, dx)` offsets in a padded
  stack. It does not support WCS offsets or subpixel interpolation.
