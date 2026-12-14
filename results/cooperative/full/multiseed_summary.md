# Cooperative SmallConNet: multiple training seeds

Training seeds: 2026, 2027, 2028.
Fixed train/validation trial split: SHA-256 f34192dc71f66e909bb842faf45943d46ee3356a9db3c07d4cf67bda9c07b2fc.
Every run calibrates its own threshold on the same independent H0 calibration set.
All runs use the same H0/H1 test trials. SD below measures training-seed variation, not a confidence interval for new datasets.

## SNR = -10 dB, target global Pfa = 0.1

| Detector | K | Fusion | Pd mean ± SD | Test Pfa mean ± SD | Seeds comparable |
|---|---:|---|---:|---:|---:|
| ED | 1 | average | 0.636 ± 0.000 | 0.107 ± 0.000 | 3/3 |
| ED | 4 | majority | 0.830 ± 0.000 | 0.117 ± 0.000 | 3/3 |
| ED | 4 | average | 0.952 ± 0.000 | 0.113 ± 0.000 | 3/3 |
| ED | 8 | majority | 0.956 ± 0.000 | 0.110 ± 0.000 | 3/3 |
| ED | 8 | average | 0.996 ± 0.000 | 0.106 ± 0.000 | 3/3 |
| DL | 1 | average | 0.794 ± 0.006 | 0.115 ± 0.004 | 3/3 |
| DL | 4 | majority | 0.935 ± 0.003 | 0.089 ± 0.008 | 3/3 |
| DL | 4 | average | 0.994 ± 0.001 | 0.110 ± 0.007 | 3/3 |
| DL | 8 | majority | 0.991 ± 0.002 | 0.102 ± 0.005 | 3/3 |
| DL | 8 | average | 1.000 ± 0.000 | 0.112 ± 0.003 | 3/3 |

## Validation-selected checkpoints

| Seed | Best epoch | Validation loss | Validation accuracy |
|---:|---:|---:|---:|
| 2026 | 10 | 0.2993 | 0.850 |
| 2027 | 6 | 0.3007 | 0.846 |
| 2028 | 19 | 0.2956 | 0.849 |

Each seed has its own checkpoint, training history, metrics, tables, and plots under a seed-specific directory.
Only rows with comparable global Pfa in every seed are plotted as fixed-Pfa comparisons.
