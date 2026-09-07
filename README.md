# imcombiners
**(Image + Combiner + Rust(rs))**, made for Python.

<p align="center">
  <img src="logo.png" alt="imcombiners logo" width="170">
</p>


`imcombiners` combines astronomical image stacks. Pure reductions and generic
sigma clipping use the companion [`reducers`][package-reducers] package;
imcombiners provides the image workflow, CCD noise model, and IRAF rejection
rules. Stack reductions and built-in zero/scale statistics skip both `NaN`
and `inf`.

Documentation: https://ysbach.github.io/imcombiners/
GitHub: https://github.com/ysBach/imcombiners

The package started as a tool for the main developer(@ysBach)'s reduction tools ([ysfitsutilpy](https://github.com/ysBach/ysfitsutilpy)). It is a result of their graduate school life, TA experience (2016-2023), and astropy image combination TF experience (2020). After years of use & trial using `numba`, I finally rewrote the core in Rust for better speed, reliability, and maintainability.

Now it targets a modern Python API around Rust kernels, with IRAF `IMCOMBINE` compatibility but with **better speed & API**.
Tests and benchmark material compare supported paths against IRAF, Astropy/NumPy, `ccdproc`, and `bottleneck` where appropriate. On a personal laptop (Apple M4 Pro), I experience a factor of few speedup over IRAF and dozens times over Python-based tools (astropy/ccdproc/bottleneck) for typical use cases. See the Documentation.


## First Look
The package has **four** usage modes:

1. Recommended: **Standard `Combiner().combine()`** approach,
2. CLI-friendly: compact `ndcombine()` wrapper,
3. Deep-inspection: **Chained `Combiner()`**, and
4. Advanced: direct kernel calls.

Start with standard `Combiner` usage for ordinary Python workflows.

```python
import numpy as np
import imcombiners as imc

rng = np.random.default_rng(20250311)
stack = rng.normal(1000, 5, (15, 256, 256)).astype("float32")

cmb = imc.Combiner(stack)
out = cmb.combine(
    "median",  # final stack-combination method
    # 1. Optional pre-rejection threshold masking
    thresholds=(0.0, 65000.0),
    # 2. Optional per-image zero/scale normalization
    zero=None,
    scale="median",
    # 3. Optional pixel rejection before final combination
    rejectors=[
        imc.MinMaxClip(n_min=1, n_max=0.1),
        imc.SigClip(sigma=3.0, maxiters=5),
    ],
    diagnostics=None,  # output-only fast path
)
```

See [docs/quarto/index.qmd](docs/quarto/index.qmd#first-look) for the detailed explanations, API-level guidance, and conventions behind this example.

## Features

- Stack combination: mean, median, lower median, percentiles, sum, min, max, variance, and weighted mean via `weight=`.
- 1-D rejection helpers: `imcombiners.kernels` exposes `_1d` functions such as `sigclip_mask_1d`, `pclip_1d`, and `minmax_combine_1d`. Use the companion `reducers` package for standalone fast reductions such as mean, median, percentile, and variance.
- Pixel rejection: sigma, CCD noise-model, iterative linear, min/max, and IRAF-style percentile clipping. Rejection centers accept mean, median, and lower median (`lmedian`/`lmed`).
- Pipeline helpers: threshold masking, zero/scale normalization, offset padding, masks, `diagnostics=None|"simple"|"full"`, and output-only fast paths.
- See documentations for details and examples.

## Install

For Python projects:
```bash
uv add imcombiners
```
OR
```bash
uv pip install .
```
OR
```bash
uv pip install -e .
```

**Development checkout:** the shared sigma-clipping API currently comes from
the sibling `../reducers` source tree. A release containing that API has not
yet been selected. Publishing this migration requires releasing reducers and
updating imcombiners' dependency declarations. See the
[migration notes](docs/shared-sigma-clipping.md) for behavior changes.

For Rust crate use:

```toml
[dependencies]
imcombiners = { version = "<version>", default-features = false }
```

The `kernel` module is available to Rust consumers without Python or NumPy.
The library crate is named `_core`; for example,
`use _core::kernel::combine::{combine_axis0, CombineKind};`.
Stack-combination kernels expect contiguous C-order arrays shaped `(N, H, W)`.

The default `python` Cargo feature enables the Python bindings. The
`extension-module` feature also enables `python` and is selected automatically
by the existing Maturin configuration, so Python installation commands are unchanged.

To build, test, and inspect the Rust-only dependency graph:

```bash
cargo build --locked --no-default-features
cargo test --locked --no-default-features
cargo tree --locked --no-default-features --target all
```


## Testing and Benchmarks

```bash
uv run --extra test pytest
uv run --extra bench python benchmarks/benchmark_combine.py
uv run python benchmarks/benchmark_threads.py
```

`--quick` runs the smoke benchmark matrix. Omit it to run the full table that
backs the published benchmark documentation.

The test extra includes Matplotlib for the logo test. To use an already active
development environment, run `uv run --active --no-sync pytest` after installing
the test dependencies. Set `IMC_PERF_TEST=1` to enable the performance checks.
Benchmark environment tables report the compiled Rust `reducers` version and
source separately from the installed Python distribution. Older builds report
`unknown`; an unavailable extension reports `unavailable`.

For version tags and automated PyPI/crates.io publishing, see
[the release procedure](https://github.com/ysBach/imcombiners/blob/main/RELEASING.md).

[package-reducers]: https://github.com/ysbach/reducers
