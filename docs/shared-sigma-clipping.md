# Numerical behavior

`imcombiners` uses `reducers` 0.4 for generic reductions, sigma clipping, and
mask growth. IMC supplies image layout, normalization, pipeline diagnostics,
and CCD, linear, minmax, and IRAF percentile rejection rules.

## Statistics and normalization

Stack reductions and built-in zero/scale statistics skip both `NaN` and
infinities. For example, `scale="mean"` with `scale_to_0th=False` resolves
`[1, inf, 3]` to `2`. Floating-point summation follows reducers' conventions.

Sigma-clipped normalization flattens each plane to `float64` samples and calls
reducers with `nkeep=0` and rollback disabled. Rejections accumulate across
iterations. No finite survivors produces `NaN`, which normalization validation
rejects. Extreme residual squares can overflow or underflow.

## Sigma clipping and mask growth

IMC image clipping defaults to `nkeep=1` with survivor rollback enabled.
An earlier rejection stays rejected; a violated survivor limit restores only
the current iteration. Input masks and nonfinite samples remain excluded.
Values exactly on a threshold survive. MAD uses `1.4826` and ignores `ddof`.
Diagnostics retain the last valid attempted spread, including a rolled-back
iteration.

Mask growth uses an exact Euclidean radius within each image. Axis 0 is the
stack axis and never grows across images. A zero radius returns a copy;
a radius below one adds no integer-grid neighbors.

## Implementation and measurements

Python reductions, generic sigma clipping, and mask growth call the reducers
extension. CCD and IRAF-specific rejection use IMC's extension. Each extension
owns its Rayon runtime. Public Rust adapters provide ndarray layout and output
conversion around reducers' kernels.

Record both Python package versions and compiled Rust dependency provenance
when benchmarking. The 2026-09-06 timing tables describe their recorded builds;
they do not measure the current checkout.
