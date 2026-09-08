# Recorded benchmark results

These measurements use release builds of imcombiners 0.1.2 and reducers 0.4.0
on 2026-09-08. Timings apply to the recorded builds and workloads; package
versions alone do not identify a native build.

The IRAF normalization cases supply both zero and scale; they do not measure
scale-only normalization.

| Results | Where they are used |
|---|---|
| [Image combination](image-combine.md) | Included directly in the [image benchmark page](../../docs/quarto/performance/image-benchmarks.qmd) |
| [IRAF comparison](iraf.md) | Included directly in the same page; retains all case variants |
| [Environment and build identities](environment.json) | Versions, thread settings, source/binary hashes, commands, and run times for these results |
| [Performance-guide execution](performance-guide.json) | Captured output from all seven guide cells; includes the measured API and preparation examples |

## Reproduce

Run from the repository root in an active environment containing the built
packages and benchmark dependencies. The recorded versions are Python 3.13.11,
NumPy 2.5.2, Astropy 7.2.0, Bottleneck 1.6.0, ccdproc 2.5.1, and fitsio 1.3.0.
Build both extensions from the sources you intend to measure; an unchanged
package version alone does not identify a native build.

Set the measured thread configuration before starting Python:

```sh
export RAYON_NUM_THREADS=14 REDUCERS_IGNORE_TUNED_GRAINS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset REDUCERS_PARALLEL_GRAINS_FILE
unset REDUCERS_AXIS_SCAN_PLAIN_GRAIN REDUCERS_AXIS_SCAN_NAN_GRAIN
unset REDUCERS_AXIS_SCAN_VAR_GRAIN REDUCERS_AXIS_WEIGHTED_GRAIN
unset REDUCERS_AXIS_ORDER_MEDIAN_GRAIN REDUCERS_AXIS_ORDER_PERCENTILE_GRAIN
unset REDUCERS_MINMAX_1D_GRAIN

uv run --active --no-sync --offline python benchmarks/benchmark_combine.py \
  --height 512 --width 512 --repeats 5 --warmups 1 > image-combine.md

# Set IRAF_ROOT and IRAF_ECL to a complete IRAF installation and its executable.
uv run --active --no-sync --offline python benchmarks/IRAF/scripts/benchmark_iraf.py \
  --height 512 --width 512 --repeats 3 --iraf-baseline tiny-imcombine \
  --iraf-root "$IRAF_ROOT" --ecl "$IRAF_ECL" --output iraf.md
```

Run each benchmark without competing CPU workloads.
Fourteen Rayon threads match this run; they are not a measured optimum.

The performance-guide examples execute on render. Render them explicitly when
checking freshness:

```sh
QUARTO_PYTHON="$(uv run --active --no-sync --offline python -c 'import sys; print(sys.executable)')" \
  quarto render docs/quarto/performance/max-performance.qmd --execute --no-cache
```

## Update the published measurements

Replace the complete result set after all validation gates pass. Keep timing
rows, settings, and build identities from the same run. The image page includes
the reports directly; it has no second copy of their timing tables. Check the
rendered documentation links and update artifact hashes in `environment.json`.

The saved guide output was captured with IPython, including numerical
assertions, and rendered with Quarto. The guide executes its cells on render.
