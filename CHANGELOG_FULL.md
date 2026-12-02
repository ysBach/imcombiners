# Changelog (full)

This file keeps every detail. The short summary is in [CHANGELOG.md](CHANGELOG.md).

All notable changes to `imcombiners`. This project follows [Semantic Versioning](https://semver.org).

## [0.1.3] — 2026-12-02

### Breaking
* CCD clipping: the IRAF `sigscale` gate dropped the applied zeros `Z_i` and scales `S_i`
  from the noise model for zero-only offsets and for equal scales. When `Combiner`
  derives `scales` and `zeros` from its zero and scale steps, it now always passes
  `(S_i, Z_i / S_i)`. `CcdClip(sigscale=...)` keeps IRAF's gate for parity: with a number
  (IRAF default `0.1`), they pass only when the scales differ from each other and one
  scale differs from 1 by more than `sigscale`. `0.0` never passes them. `None` (default)
  always passes them.
* Growth dilated the whole rejection mask, so input-masked, threshold-excluded and
  non-finite samples removed valid neighbours. Growth now dilates only the samples that
  the rejection algorithm removed, then adds the ungrown mask back (IRAF's rule).

### Changed
* Declare BSD-3-Clause in the Python and Rust package metadata to match the project license.
* Require reducers 0.5.0 or later. Its percentiles, used by the Rust
  `percentiles_axis0`, are exact at whole ranks.
* `ndcombine` and `Combiner.reject` no longer copy full stack-shaped masks that nothing
  changes. `Combiner` still copies `self.mask` for full diagnostics.

### Fixed
* `ndcombine` without diagnostics grew the rejection mask on the flattened `(N, P, 1)`
  workspace for stacks with 3 or more spatial axes. It now grows once on the original
  spatial shape, for all four rejection methods.

## [0.1.2] — 2026-11-12

### Fixed
* Use reducers' stable variance and overflow-safe median arithmetic in rejection.
* Correct CCD clipping for non-default gain, sensitivity noise, and per-image
  scale/zero vectors, including IRAF's sorted-tail behavior.
* Ignore `ddof` for MAD clipping; repair opt-in IRAF and performance validation.
* Synchronize API documentation and tutorials, including equations, defaults,
  mask/growth semantics, and the limits of IRAF compatibility.
* Scale-only normalization, such as `zero=None, scale=[1, 2]`, copied the
  full stack before division; division now allocates its output directly,
  preserving input arrays, masks, and dtype promotion.
* Normalization `zero="mean"` on `[1, inf]` previously failed; it now gives `1`.
  `zero="median"` on `[1e308, 1e308]` previously overflowed and failed; it now
  gives `1e308`. Plain statistics skip both NaN and infinities.
* Sigma-clipped normalization now accumulates rejections. For `[0, 1, 3, 7, 8]`
  with `sigma=(0.5, 1.5)`, `zero="sigclip_mean"` previously re-admitted `8` and
  returned `8`; it now returns `7`. Zero spread now runs the residual
  test instead of stopping early; floating-point underflow still applies.
* Thread benchmarks accepted any nonempty output; they now check shape and
  values against NumPy/Astropy before timing. Standalone image reports now
  include shape, repeats, warmups, tolerances, and thread environment settings.
* Generated API pages showed `diagnostics=None` and `threshold(upp=-inf)`;
  they now preserve the actual defaults, `"simple"` and `np.inf`, and parameter
  choices. Ownership, growth, normalization, and performance descriptions now
  match the implementation. `make docs-tutorials` used a missing profile; it
  now executes the tutorial files, and `DOCS_PYTHON` selects an existing environment.
* Image benchmark pages duplicated timing tables; they now include the saved
  image and IRAF reports with their measured settings.
* API and benchmark docs described implementation history; they now state
  current behavior, such as `float64` weighted-average outputs, and measurement
  methods.

### Changed
* Simplify rejection parallel dispatch without changing its crossover threshold.
* Update Rust dependencies to PyO3 0.29, numpy 0.29, ndarray 0.17, and reducers
  0.4.0. Record compiled reducers provenance separately from Python metadata.
* Require `reducers>=0.4.0`; generic sigma clipping now uses its
  `axis_order_median` thread-grain setting.
* Rust builds required a neighboring `../reducers` checkout; now use the
  published `reducers 0.4.0` crate with registry provenance in `Cargo.lock`.
* Require `astro-ndslice>=0.4`. Development installs used `astro-ndslice 0.2`
  despite the current 0.4 checkout; uv now resolves it from the editable sibling.
* Publish Python wheels/source distributions and the Rust crate automatically
  from matching `v*` tags after release checks pass.

### Compatibility
* Summation order changes the rounding of selected reductions.
  For `[1e16, 1, -1e16, 1, 1]`, CCD mean with `maxiters=0` changes from `0.4` to
  `0.2`; MinMax mean with no rejection changes from `0.0` to `0.6`.
  Rust reduction and mask-growth adapters reject Fortran-order views instead
  of misreading them.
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
