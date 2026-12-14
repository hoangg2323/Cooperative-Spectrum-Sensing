# Cooperative sensing results (full)

Simulation: shared QPSK/8PSK source per H1 trial, independent two-path Rayleigh channel and AWGN per user.
SmallConNet is retrained on the new Python E/PSD/cyclic-autocorrelation features.
Thresholds use H0 calibration only; Pd and Pfa below use independent test trials.

## Fixed global Pfa target 0.1 at SNR = -10 dB

| Detector | K | Fusion | Pd | Test Pfa | Comparable |
|---|---:|---|---:|---:|---|
| ED | 1 | average | 0.636 | 0.107 | True |
| ED | 4 | majority | 0.830 | 0.117 | True |
| ED | 4 | average | 0.952 | 0.113 | True |
| ED | 8 | majority | 0.956 | 0.110 | True |
| ED | 8 | average | 0.996 | 0.106 | True |
| DL | 1 | average | 0.792 | 0.119 | True |
| DL | 4 | majority | 0.944 | 0.097 | True |
| DL | 4 | average | 0.993 | 0.105 | True |
| DL | 8 | majority | 0.990 | 0.099 | True |
| DL | 8 | average | 1.000 | 0.123 | True |

189/192 fixed-Pfa configurations satisfy |test Pfa - 0.1| <= 0.03.
Other configurations are flagged in fixed_pfa.csv and excluded from fixed-Pfa plots:

- SNR -15 dB, ED, K=2, average: calibration Pfa 0.100, test Pfa 0.066
- SNR -15 dB, DL, K=8, average: calibration Pfa 0.100, test Pfa 0.065
- SNR 5 dB, DL, K=8, majority: calibration Pfa 0.100, test Pfa 0.143

## Per-user cost, SNR = -10 dB

Measured one observation at a time (batch size 1), as a single sensing user would run it.
ED needs only block energies; DL needs the full 64x4 features and one SmallConNet pass.

| Detector | Feature ms/user | Local detector ms/user | Parameters |
|---|---:|---:|---:|
| ED | 0.0112 | 0.0066 | 0 |
| DL | 0.9469 | 0.2935 | 35134 |

## Cost at K=8, SNR = -10 dB

| Detector | Fusion | Total compute ms/trial | Parallel latency ms | Report bits/trial |
|---|---|---:|---:|---:|
| ED | majority | 0.142 | 0.018 | 8 |
| ED | average | 0.142 | 0.018 | 256 |
| DL | majority | 9.924 | 1.240 | 8 |
| DL | average | 9.924 | 1.240 | 256 |

Runtime is measured on this host and excludes radio transmission delay.
Total compute adds all K users; parallel latency assumes users sense simultaneously.

## Reporting error with re-calibrated threshold, K=8, SNR = -10 dB

The threshold is re-designed for each pe so that global Pfa stays near 0.1.
Pd is reported only where that is achievable (|test Pfa - 0.1| <= 0.03).

| Detector | Fusion | pe | Pd | Test Pfa | Lowest reachable Pfa |
|---|---|---:|---:|---:|---:|
| ED | or | 0.00 | 0.988 | 0.111 | 0.000 |
| ED | or | 0.05 | n/a | 0.332 | 0.351 |
| ED | or | 0.10 | n/a | 0.569 | 0.561 |
| ED | and | 0.00 | 0.654 | 0.099 | 0.000 |
| ED | and | 0.05 | 0.468 | 0.095 | 0.000 |
| ED | and | 0.10 | 0.311 | 0.087 | 0.000 |
| ED | majority | 0.00 | 0.956 | 0.110 | 0.000 |
| ED | majority | 0.05 | 0.928 | 0.117 | 0.000 |
| ED | majority | 0.10 | 0.863 | 0.114 | 0.001 |
| DL | or | 0.00 | 0.999 | 0.093 | 0.000 |
| DL | or | 0.05 | n/a | 0.363 | 0.346 |
| DL | or | 0.10 | n/a | 0.561 | 0.565 |
| DL | and | 0.00 | 0.834 | 0.104 | 0.000 |
| DL | and | 0.05 | 0.582 | 0.118 | 0.000 |
| DL | and | 0.10 | 0.371 | 0.096 | 0.000 |
| DL | majority | 0.00 | 0.990 | 0.099 | 0.000 |
| DL | majority | 0.05 | 0.982 | 0.102 | 0.000 |
| DL | majority | 0.10 | 0.940 | 0.100 | 0.000 |

## Notes for interpretation

- reporting_error_effect.png keeps the pe=0 threshold, so its pe>0 curves are not fixed-Pfa comparisons; use reporting_error_recalibrated.png to compare rules at the same global Pfa.
- With OR, any flipped 0 becomes a false alarm, so global Pfa cannot fall below 1-(1-pe)^K (about 0.34 for K=8, pe=0.05 and 0.57 for K=8, pe=0.10) at any threshold.
- Majority uses floor(K/2)+1 votes, so at K=2 it is identical to AND.
- Thresholds are calibrated separately at each SNR, which assumes the noise power is known.
- Users have independent channels; correlated shadowing between nearby users would reduce the cooperative gain.
