# CHAOSCAM — Measured Performance Benchmarks

All numbers below are **live measured values** captured via `python3 -m chaoscam benchmark` (`time.perf_counter()` and `tracemalloc`) — zero fabricated values.

## Environment
- **Timestamp (UTC)**: `2026-12-25T07:57:05.987085+00:00`
- **Platform**: `macOS-27.3.1-arm64-arm-64bit-Mach-O` (`arm64`, Apple M5)
- **Python / NumPy / SciPy / OpenCV**: `3.14.6` / `2.5.4` / `1.16.2` / `5.0.0`

## Results

| Benchmark | Status | Elapsed (ms) | Peak Memory (KB) | Key Throughput / Detail |
|---|---|---:|---:|---|
| `oracle_derivatives` | `ok` | 39.22 | 1.4 | 50,998 evals/s |
| `oracle_dop853` | `ok` | 472.42 | 477.6 | 21.2× realtime |
| `synthetic_video_generation` | `ok` | 76.74 | 2767.9 | 781.9 FPS |
| `physics_derivatives` | `ok` | 409.89 | 2.9 | 24,397 evals/s |
| `dop853_solver` | `ok` | 849.76 | 1553.4 | 11.8× realtime |
| `ensemble_integration` | `ok` | 762.29 | 88.9 | 167,916 member-steps/s |
| `tracking_throughput` | `ok` | 144.85 | 5412.1 | 414.2 FPS |
| `forecast_latency` | `ok` | 185.09 | 103.0 | 301 samples |

## Reproduce
```bash
python3 -m chaoscam benchmark --output benchmarks/latest.json
```
