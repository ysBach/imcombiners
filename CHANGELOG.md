# Changelog

All notable changes to `imcombiners`. This project follows [Semantic Versioning](https://semver.org).

## Unreleased

* Delegate shared reductions and sigma clipping to `reducers`. For example,
  `ndcombine(..., reject="sigclip")` previously ran a local clipping loop; it
  now calls the shared engine with the same public rollback defaults. Stack
  traversal, selected means/extrema, and the Rust `Float` trait are shared too.
* Normalization `zero="mean"` on `[1, inf]` previously failed; it now gives `1`.
  `zero="median"` on `[1e308, 1e308]` previously overflowed and failed; it now
  gives `1e308`. Plain statistics skip both NaN and infinities through reducers.
* Sigma-clipped normalization now accumulates rejections. For `[0, 1, 3, 7, 8]`
  with `sigma=(0.5, 1.5)`, `zero="sigclip_mean"` previously re-admitted `8` and
  returned `8`; it now returns `7`. Zero spread now runs the shared residual
  test instead of stopping early; floating-point underflow still applies.
* Remove private `_core` reduction functions; replace `_core.combine(a, "mean")`
  with `ndcombine(a, combine="mean")` or `reducers.nanmean(a, axis=0,
  ignore_inf=True)`. Custom Rust element types now implement `reducers::Float`.
  Rust stack adapters now reject Fortran-order views instead of misreading them.
* Selected reductions now follow reducers' summation and tie conventions.
  For `[1e16, 1, -1e16, 1, 1]`, CCD mean with `maxiters=0` changes from `0.4` to
  `0.2`; MinMax mean with no rejection changes from `0.0` to `0.6`. Boundary
  decisions and signed-zero diagnostics can change. Python requires reducers
  `>=0.3.2`; the Rust lockfile now matches the sibling source. Shared clipping
  requires that unpublished source until a reducers release includes its API.

## [0.1.2] — 2026-09-06

### Fixed
* Use reducers' stable variance and overflow-safe median arithmetic in rejection.
* Correct CCD clipping for non-default gain, sensitivity noise, and per-image
  scale/zero vectors, including IRAF's sorted-tail behavior.
* Ignore `ddof` for MAD clipping; repair opt-in IRAF and performance validation.
* Synchronize API documentation and tutorials, including equations, defaults,
  mask/growth semantics, and the limits of IRAF compatibility.

### Changed
* Simplify rejection parallel dispatch without changing its crossover threshold.
* Update Rust dependencies to PyO3 0.29, numpy 0.29, ndarray 0.17, and reducers
  0.3.2. Record compiled reducers provenance separately from Python metadata.
* Publish Python wheels/source distributions and the Rust crate automatically
  from matching `v*` tags after release checks pass.

### Compatibility
* Use `diagnostics="simple"` or `"full"` instead of the removed `full=` alias.
* Generic reductions belong in `reducers`; use `Combiner` or `ndcombine` for
  image-stack workflows rather than removed generic kernel aliases.
* Direct CCD clipping uses per-image `scales` and `zeros` instead of scalar
  `scale_ref`/`zero_ref`. Incorrect previous CCD results can change.
* PClip uses a scalar signed rank offset; tuple percentile windows are unsupported.

## [0.1.1] — 2026-06-01

### Added
* Rust core with pyo3 bindings (extension module `imcombiners._core`).
* `kernel/combine.rs`: NaN-aware `mean`, `median`, `lmedian`, `sum`, `min`, `max`, `variance`, `weighted_average` along axis 0; parallel via `rayon`.
* `kernel/reject.rs`: per-pixel `sigclip`, `ccdclip`, `minmax`, `pclip` with IRAF-style `nkeep` rollback support; `nkeep` / `maxrej` constraints; bit-coded `output_flags` diagnostics.
* `pyapi/`: one `#[pyfunction]` per operation — no string `method=...` dispatch at the FFI boundary.
* Python layer with **three API tiers**:
 * `Combiner` fluent class (recommended).
 * `imcombiners.kernels` focused functions.
 * `ndcombine(...)` one-call wrapper.
* Pure `lmedian` / `lmed` integer fast path: direct `kernels.lmedian(...)` and pure `ndcombine(..., combine="lmedian")` preserve accepted integer dtypes.
* `place_into_padded(...)` for dense integer-pixel offset placement into a padded stack, with Python axis-order `(dy, dx)` offsets.
* Frozen rejection-spec dataclasses: `SigClip`, `CcdClip`, `LinearClip`,
  `MinMaxClip`, `PClip`.
* Rejection diagnostics now return `(mask_rej, std, low, upp, nit, output_flags)`.
  `std` is the per-pixel spread used by sigma/CCD clipping and `None` for
  rejection algorithms without a spread diagnostic; `ndcombine(full=True)`
  returns this as its final item.
* `LinearClip`, a center-relative rejection spec that keeps values within
  `low_scale * center - low` and `upp_scale * center + upp` bounds using the
  per-pixel median center. The default `LinearClip()` is a no-op.
* `MinMaxClip` and `kernels.minmax` use `n_min` / `n_max` for minimum-side and
  maximum-side rejection counts. The older `n_low` / `n_high` names were
  removed before publication.
* Optimized mask-to-NaN materialization helper used by high-level masked combine paths.
* Quarto docs scaffold (`docs/quarto/`) with API reference and tutorials, including zero/scale, rejection, and offset-stacking examples.
* Benchmark script `benchmarks/benchmark_combine.py` with numerical checks before timing.
* `pyproject.toml` extras: `test`, `dev`, `docs`.

### Known gaps
* `pclip` now follows IRAF `imcombine` pclip semantics instead of the earlier percentile-window interpretation. This is a breaking change for `PClip`, `kernels.pclip`, and `ndcombine(..., reject="pclip")`: tuple `frac` values are rejected, and masks can differ from older `imcombiners` releases.
* Offset support is currently dense integer-pixel placement only; WCS/physical offset calculation, subpixel interpolation, chunked placement, and paired mask/variance placement remain downstream/future work.
* Variance is exposed through `combine="variance"` / `kernels.variance` / `Combiner.variance`; there is no separate `return_variance` flag on `ndcombine` (use `np.sqrt(var)` for an error/std map).
