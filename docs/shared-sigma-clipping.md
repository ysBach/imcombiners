# Shared reductions and sigma clipping

Generic reduction and sigma-clipping algorithms now live in `reducers`.
`imcombiners` supplies image layout, masks, normalization, and domain-specific
rejection rules.

| Operation | Implementation |
|---|---|
| Python stack reductions and plain built-in zero/scale statistics | Python `reducers`, with `ignore_inf=True` |
| Public Rust stack reductions | `reducers::axis`, with `ScanPolicy::SkipNonFinite`; imcombiners adapts shapes and output dtypes |
| Generic sigma clipping, including fused mean/median output | `reducers::sigma_clip`, with reusable per-worker storage |
| CCD, linear, minmax, and IRAF percentile rejection | Local rejection rules; selected means, medians, and extrema use reducers primitives |

The former local median, paired variance/mean, and percentile traversal loops
are removed. Their scheduling follows reducers. Rejection still schedules
image pixels in imcombiners; the shared sigma-clipping engine is serial within
each pixel. No imcombiners stack-reduction crossover threshold remains.

## Clipping contract

The Rust adapter maps `SigClipParams` to `reducers::sigma_clip::Params` without
changing the sample dtype. It passes the resolved `clip_cen` explicitly and
preserves imcombiners' survivor-limit settings. Each worker owns a reusable
`reducers::sigma_clip::Workspace`. Generic fused calls request the final mean
or median from the shared engine. CCD calls apply their local mask and reduce
the surviving source values through reducers primitives.

Clipping remains cumulative: an earlier rejection stays rejected. A violated
`nkeep` or `maxrej` limit restores only that iteration. Masks and nonfinite
samples remain excluded. MAD uses exactly `1.4826` and ignores `ddof`;
threshold equality survives. Diagnostics retain the last valid attempted
spread, which may precede a rollback.

Mean-centered spread uses reducers' paired variance/mean calculation. The
shared clipping engine retains sequential `f64` sums for other-center spread
and its final mean. Local CCD/linear centers and rank-rejection final means
now use reducers' mean primitive. Different summation order can change low
bits and threshold-boundary decisions; this migration does not promise
bitwise identity. Extreme residual squares can still overflow or underflow.

## Compatibility changes

Built-in normalization statistics now skip infinities. For a plane containing
`[1, inf, 3]`, `scale="mean"` with `scale_to_0th=False` previously produced an
invalid infinite scale; it now resolves to `2`.

Sigma-clipped normalization uses the shared 1-D engine on `float64` samples,
with `nkeep=0` and rollback disabled. Previously its separate Python loop
could admit an earlier outlier again when thresholds moved; now it stays
excluded. Zero spread no longer stops clipping by itself: the shared squared
threshold rule applies, subject to floating-point underflow. No survivors
produces `NaN`, which normalization validation rejects.

The Rust `Float` trait is re-exported from reducers. `f32` and `f64` remain
supported; custom element types must satisfy reducers' trait requirements.
Invalid sigma multipliers from direct Rust callers produce a panic through
imcombiners' infallible API; the Python boundary reports a validation error.

## Dependency and measurements

The shared clipping API currently comes from an unpublished sibling
`../reducers` checkout. Its release version is not yet selected. Publish that
API and update the dependency declarations before publishing imcombiners.
Python reducers and the Rust crate embedded in imcombiners are separate build
artifacts; record both versions when validating a release.

The recorded 2026-09-06 benchmark tables predate this migration. Consolidation
changes scheduling and allocation, so those timings do not establish the
performance of the new paths.
