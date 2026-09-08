Measured **2026-09-08 UTC** using release builds. Rayon: **14 threads**;
reducers grains: built-in defaults; BLAS/OpenMP limits: **1 thread**.

| Run setting | Value |
|---|---|
| Repeats | 3 |
| Input shape | 512x512 |
| IRAF baseline mode | `tiny-imcombine` |
| Subtracted IRAF baseline | float32=113.539, int16=113.789, uint16=109.642 ms |
| Validation | output-only `imc` results asserted against IRAF before timing |

### Environment

| item | value |
| --- | --- |
| Python | 3.13.11 |
| Kernel/OS | macOS-26.6-arm64-arm-64bit-Mach-O |
| Machine | arm64 |
| Processor | arm |
| Logical CPUs | 14 |
| imcombiners | 0.1.2 |
| reducers | 0.4.0 |
| numpy | 2.5.2 |
| bottleneck | 1.6.0 |
| astropy | 7.2.0 |
| ccdproc | 2.5.1 |
| fitsio | 1.3.0 |
| reducers (Rust) | 0.4.0 |
| reducers (Rust source) | path |

### Batched CL Throughput Timings

| group   | cases |  IRAF ms |  imc ms | IRAF/imc |
| ------- | ----: | -------: | ------: | -------: |
| all     |    96 | 1851.672 | 712.585 |     2.6x |
| sigclip |    18 |  381.849 | 147.234 |     2.6x |
| ccdclip |    30 |  598.761 | 229.934 |     2.6x |
| pclip   |    24 |  480.359 | 186.668 |     2.6x |
| minmax  |    24 |  408.619 | 178.234 |     2.3x |

### One-Case CL Timings

| op             | dtype   | N | variant   | imc ms | IRAF ms | IRAF/imc (speedup) |
| -------------- | ------- | --: | --------- | -----: | ------: | -----------------: |
| sigclip_mean   | uint16  | 7 | baseline  |  6.838 |  17.311 |               2.5x |
| ccdclip_mean   | uint16  | 7 | baseline  |  6.794 |  16.515 |               2.4x |
| pclip_mean     | uint16  | 7 | baseline  |  6.599 |  17.483 |               2.6x |
| minmax_mean    | uint16  | 7 | baseline  |  6.562 |  13.032 |               2.0x |
| sigclip_mean   | uint16  | 7 | threshold |  8.000 |  17.938 |               2.2x |
| ccdclip_mean   | uint16  | 7 | threshold |  8.583 |  18.672 |               2.2x |
| pclip_mean     | uint16  | 7 | threshold |  7.376 |  18.951 |               2.6x |
| minmax_mean    | uint16  | 7 | threshold |  7.104 |  13.540 |               1.9x |
| sigclip_mean   | uint16  | 7 | input_bpm | 10.963 |  28.412 |               2.6x |
| ccdclip_mean   | uint16  | 7 | input_bpm | 10.979 |  31.578 |               2.9x |
| pclip_mean     | uint16  | 7 | input_bpm | 11.727 |  29.428 |               2.5x |
| minmax_mean    | uint16  | 7 | input_bpm | 10.046 |  24.146 |               2.4x |
| ccdclip_mean   | uint16  | 7 | snoise    |  6.774 |  17.337 |               2.6x |
| ccdclip_mean   | uint16  | 7 | scaled    |  8.146 |  19.852 |               2.4x |
| pclip_mean     | uint16  | 7 | scaled    |  7.314 |  17.197 |               2.4x |
| minmax_mean    | uint16  | 7 | scaled    |  6.752 |  15.216 |               2.3x |
| sigclip_median | uint16  | 7 | baseline  |  7.051 |  17.748 |               2.5x |
| ccdclip_median | uint16  | 7 | baseline  |  6.857 |  18.219 |               2.7x |
| pclip_median   | uint16  | 7 | baseline  |  6.733 |  18.132 |               2.7x |
| minmax_median  | uint16  | 7 | baseline  |  6.231 |  14.341 |               2.3x |
| sigclip_median | uint16  | 7 | threshold |  7.597 |  18.614 |               2.5x |
| ccdclip_median | uint16  | 7 | threshold |  7.632 |  16.998 |               2.2x |
| pclip_median   | uint16  | 7 | threshold |  6.910 |  19.602 |               2.8x |
| minmax_median  | uint16  | 7 | threshold |  7.287 |  15.159 |               2.1x |
| sigclip_median | uint16  | 7 | input_bpm | 10.661 |  28.443 |               2.7x |
| ccdclip_median | uint16  | 7 | input_bpm | 10.609 |  27.864 |               2.6x |
| pclip_median   | uint16  | 7 | input_bpm | 10.717 |  28.495 |               2.7x |
| minmax_median  | uint16  | 7 | input_bpm | 10.269 |  25.870 |               2.5x |
| ccdclip_median | uint16  | 7 | snoise    |  7.084 |  17.930 |               2.5x |
| ccdclip_median | uint16  | 7 | scaled    |  7.199 |  18.081 |               2.5x |
| pclip_median   | uint16  | 7 | scaled    |  7.704 |  18.107 |               2.4x |
| minmax_median  | uint16  | 7 | scaled    |  7.136 |  14.816 |               2.1x |
| sigclip_mean   | int16   | 7 | baseline  |  5.773 |  15.434 |               2.7x |
| ccdclip_mean   | int16   | 7 | baseline  |  5.477 |  15.842 |               2.9x |
| pclip_mean     | int16   | 7 | baseline  |  5.325 |  15.906 |               3.0x |
| minmax_mean    | int16   | 7 | baseline  |  5.666 |  11.246 |               2.0x |
| sigclip_mean   | int16   | 7 | threshold |  6.561 |  19.288 |               2.9x |
| ccdclip_mean   | int16   | 7 | threshold |  6.503 |  17.398 |               2.7x |
| pclip_mean     | int16   | 7 | threshold |  6.141 |  16.411 |               2.7x |
| minmax_mean    | int16   | 7 | threshold |  6.177 |  12.257 |               2.0x |
| sigclip_mean   | int16   | 7 | input_bpm |  9.454 |  26.932 |               2.8x |
| ccdclip_mean   | int16   | 7 | input_bpm |  9.200 |  26.641 |               2.9x |
| pclip_mean     | int16   | 7 | input_bpm |  9.732 |  27.420 |               2.8x |
| minmax_mean    | int16   | 7 | input_bpm |  8.866 |  24.017 |               2.7x |
| ccdclip_mean   | int16   | 7 | snoise    |  5.627 |  15.378 |               2.7x |
| ccdclip_mean   | int16   | 7 | scaled    |  5.812 |  18.943 |               3.3x |
| pclip_mean     | int16   | 7 | scaled    |  6.162 |  17.010 |               2.8x |
| minmax_mean    | int16   | 7 | scaled    |  5.489 |  11.117 |               2.0x |
| sigclip_median | int16   | 7 | baseline  |  5.821 |  14.691 |               2.5x |
| ccdclip_median | int16   | 7 | baseline  |  5.751 |  18.674 |               3.2x |
| pclip_median   | int16   | 7 | baseline  |  5.644 |  17.077 |               3.0x |
| minmax_median  | int16   | 7 | baseline  |  5.674 |  13.534 |               2.4x |
| sigclip_median | int16   | 7 | threshold |  6.369 |  15.856 |               2.5x |
| ccdclip_median | int16   | 7 | threshold |  6.423 |  15.897 |               2.5x |
| pclip_median   | int16   | 7 | threshold |  6.278 |  15.746 |               2.5x |
| minmax_median  | int16   | 7 | threshold |  6.115 |  13.412 |               2.2x |
| sigclip_median | int16   | 7 | input_bpm |  9.377 |  26.873 |               2.9x |
| ccdclip_median | int16   | 7 | input_bpm |  9.468 |  26.155 |               2.8x |
| pclip_median   | int16   | 7 | input_bpm |  9.352 |  26.866 |               2.9x |
| minmax_median  | int16   | 7 | input_bpm |  9.191 |  24.032 |               2.6x |
| ccdclip_median | int16   | 7 | snoise    |  6.076 |  14.077 |               2.3x |
| ccdclip_median | int16   | 7 | scaled    |  6.866 |  18.634 |               2.7x |
| pclip_median   | int16   | 7 | scaled    |  6.149 |  15.909 |               2.6x |
| minmax_median  | int16   | 7 | scaled    |  6.285 |  13.671 |               2.2x |
| sigclip_mean   | float32 | 7 | baseline  |  7.635 |  16.558 |               2.2x |
| ccdclip_mean   | float32 | 7 | baseline  |  7.239 |  16.394 |               2.3x |
| pclip_mean     | float32 | 7 | baseline  |  7.875 |  16.953 |               2.2x |
| minmax_mean    | float32 | 7 | baseline  |  6.939 |  13.088 |               1.9x |
| sigclip_mean   | float32 | 7 | threshold |  8.620 |  17.016 |               2.0x |
| ccdclip_mean   | float32 | 7 | threshold |  8.241 |  17.346 |               2.1x |
| pclip_mean     | float32 | 7 | threshold |  8.133 |  18.498 |               2.3x |
| minmax_mean    | float32 | 7 | threshold |  8.029 |  15.460 |               1.9x |
| sigclip_mean   | float32 | 7 | input_bpm | 11.300 |  28.200 |               2.5x |
| ccdclip_mean   | float32 | 7 | input_bpm | 11.261 |  28.154 |               2.5x |
| pclip_mean     | float32 | 7 | input_bpm | 11.126 |  28.155 |               2.5x |
| minmax_mean    | float32 | 7 | input_bpm | 10.595 |  24.506 |               2.3x |
| ccdclip_mean   | float32 | 7 | snoise    |  7.898 |  15.683 |               2.0x |
| ccdclip_mean   | float32 | 7 | scaled    |  8.621 |  19.985 |               2.3x |
| pclip_mean     | float32 | 7 | scaled    |  8.037 |  16.854 |               2.1x |
| minmax_mean    | float32 | 7 | scaled    |  6.943 |  12.352 |               1.8x |
| sigclip_median | float32 | 7 | baseline  |  7.347 |  15.866 |               2.2x |
| ccdclip_median | float32 | 7 | baseline  |  7.471 |  15.376 |               2.1x |
| pclip_median   | float32 | 7 | baseline  |  7.618 |  16.300 |               2.1x |
| minmax_median  | float32 | 7 | baseline  |  6.537 |  14.168 |               2.2x |
| sigclip_median | float32 | 7 | threshold |  8.392 |  16.939 |               2.0x |
| ccdclip_median | float32 | 7 | threshold |  9.523 |  17.146 |               1.8x |
| pclip_median   | float32 | 7 | threshold | 13.703 |  18.270 |               1.3x |
| minmax_median  | float32 | 7 | threshold |  8.173 |  20.620 |               2.5x |
| sigclip_median | float32 | 7 | input_bpm | 12.343 |  28.890 |               2.3x |
| ccdclip_median | float32 | 7 | input_bpm | 12.889 |  26.864 |               2.1x |
| pclip_median   | float32 | 7 | input_bpm | 10.813 |  29.975 |               2.8x |
| minmax_median  | float32 | 7 | input_bpm | 11.101 |  28.984 |               2.6x |
| ccdclip_median | float32 | 7 | snoise    |  7.559 |  16.034 |               2.1x |
| ccdclip_median | float32 | 7 | scaled    |  8.167 |  18.825 |               2.3x |
| pclip_median   | float32 | 7 | scaled    |  8.243 |  17.596 |               2.1x |
| minmax_median  | float32 | 7 | scaled    |  7.645 |  14.977 |               2.0x |
