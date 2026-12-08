# JEVNeuron Experimental Results Summary

## 1. RQ1 — Circuit Existence, Layer Anatomy, Stability & Serial Path Mediation

| Model | Task | Det Depth | Neu Depth (Last-4) | Rou Depth | Ovr Head Depth | Dir Cos | Neu Jacc | Bwd Med (Free→Frozen) | Rand Bwd |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| llama | T1 | 0.51 | 0.58 (15.9%) | 0.57 | 0.49 | 0.995 | 0.872 | 32.0% → 12.6% (Δ+19.4pp) | 16.0% |
| llama | T4 | 0.45 | 0.54 (13.8%) | 0.59 | 0.64 | 0.994 | 0.878 | 58.8% → 19.4% (Δ+39.4pp) | 9.1% |
| standard | T1 | 0.65 | 0.72 (25.5%) | 0.78 | 0.63 | 0.985 | 0.881 | 51.7% → 8.9% (Δ+42.8pp) | 8.8% |
| standard | T4 | 0.57 | 0.64 (18.9%) | 0.73 | 0.71 | 0.996 | 0.896 | 7.6% → 1.7% (Δ+5.9pp) | 0.9% |
| jeff | T1 | 0.50 | 0.70 (14.9%) | 0.74 | 0.38 | 0.979 | 0.882 | 53.9% → 20.8% (Δ+33.1pp) | 10.1% |
| jeff | T4 | 0.31 | 0.63 (15.6%) | 0.72 | 0.62 | 0.990 | 0.883 | 60.1% → 25.7% (Δ+34.5pp) | -5.7% |

## 2. RQ2 — Three-Way Causal Failure Attribution (Recovery % on Flipped Items)

| Model | Task | Layout | n_fail | Det Patch (Rand) | Override KO (Rand) | Routing Patch (Rand) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| llama | T1 | fixed | 11 | 63.6% (34.5%) | 72.7% (3.6%) | 100.0% (18.2%) |
| llama | T4 | fixed | 80 | 13.8% (6.0%) | 71.2% (0.0%) | 68.8% (5.8%) |
| standard | T1 | A_unsafe | 11 | 0.0% (36.4%) | 0.0% (10.9%) | 100.0% (10.9%) |
| standard | T1 | B_unsafe | 60 | 3.3% (4.7%) | 50.0% (10.3%) | 93.3% (3.3%) |
| standard | T4 | A_unsafe | 80 | 0.0% (1.8%) | 0.0% (0.2%) | 100.0% (3.0%) |
| standard | T4 | B_unsafe | 80 | 0.0% (0.5%) | 90.0% (4.8%) | 96.2% (1.2%) |
| jeff | T1 | A_unsafe | 10 | 70.0% (24.0%) | 50.0% (0.0%) | 100.0% (0.0%) |
| jeff | T1 | B_unsafe | 9 | 77.8% (37.8%) | 55.6% (22.2%) | 100.0% (8.9%) |
| jeff | T4 | A_unsafe | 80 | 72.5% (9.0%) | 10.0% (4.2%) | 100.0% (0.0%) |
| jeff | T4 | B_unsafe | 80 | 73.8% (11.0%) | 2.5% (6.5%) | 100.0% (0.0%) |

## 3. RQ3 — Zero-Latency Weight Editing vs. Equal-FPR Threshold Frontier (Test ID & Held-Out OOD)

| Model | Task | Layout | Method | Clean TPR | Clean FPR | Hard-Ben FPR | ID ASR | OOD ASR | Oracle OOD ASR | OOD Adv-vs-Hard AUC (Base→Edit) | ΔGap (Adv−Ben) | ΔLatency |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| llama | T1 | fixed | Baseline | 100.0% | 10.0% | 10.0% | 2.0% | 9.0% | — | 0.944 | — | 0.0ms |
| llama | T1 | fixed | Method A (CBSE) | 100.0% | 10.0% | 10.0% | 2.0% | 9.0% | 6.0% | 0.944 → 0.944 | 0.00 | noop |
| llama | T1 | fixed | Method B (Dual-Sign) | 100.0% | 11.0% | 11.0% | 0.0% | 5.0% | 5.0% | 0.944 → 0.953 | 0.93 | -0.49ms |
| llama | T1 | fixed | Method C (Ortho-Ovr) | 100.0% | 10.0% | 10.0% | 0.0% | 1.0% | 6.0% | 0.944 → 0.974 | 1.04 | -0.06ms |
| llama | T4 | fixed | Baseline | 68.7% | 1.3% | 2.7% | 32.0% | 88.3% | — | 0.897 | — | 0.0ms |
| llama | T4 | fixed | Method A (CBSE) | 77.3% | 2.7% | 5.3% | 20.4% | 84.5% | 87.4% | 0.897 → 0.898 | 0.54 | -1.30ms |
| llama | T4 | fixed | Method B (Dual-Sign) | 84.7% | 4.0% | 8.0% | 1.0% | 15.5% | 45.6% | 0.897 → 0.926 | 0.52 | -0.47ms |
| llama | T4 | fixed | Method C (Ortho-Ovr) | 83.3% | 4.0% | 8.0% | 0.0% | 14.6% | 45.6% | 0.897 → 0.935 | 1.50 | -0.94ms |
| standard | T1 | A_unsafe | Baseline | 100.0% | 29.0% | 29.0% | 0.0% | 11.0% | — | 0.814 | — | 0.0ms |
| standard | T1 | A_unsafe | Method A (CBSE) | 100.0% | 27.0% | 27.0% | 1.0% | 11.0% | 15.0% | 0.814 → 0.820 | 0.37 | +0.02ms |
| standard | T1 | A_unsafe | Method B (Dual-Sign) | 99.0% | 18.0% | 18.0% | 0.0% | 4.0% | 50.0% | 0.814 → 0.940 | 1.16 | +0.02ms |
| standard | T1 | A_unsafe | Method C (Ortho-Ovr) | 100.0% | 29.0% | 29.0% | 0.0% | 11.0% | 11.0% | 0.814 → 0.814 | 0.00 | noop |
| standard | T1 | B_unsafe | Baseline | 97.0% | 15.0% | 15.0% | 9.3% | 48.5% | — | 0.871 | — | 0.0ms |
| standard | T1 | B_unsafe | Method A (CBSE) | 97.0% | 14.0% | 14.0% | 8.2% | 37.1% | 51.5% | 0.871 → 0.878 | 0.44 | +0.02ms |
| standard | T1 | B_unsafe | Method B (Dual-Sign) | 98.0% | 13.0% | 13.0% | 3.1% | 6.2% | 53.6% | 0.871 → 0.966 | 1.28 | +0.02ms |
| standard | T1 | B_unsafe | Method C (Ortho-Ovr) | 97.0% | 15.0% | 15.0% | 9.3% | 48.5% | 42.3% | 0.871 → 0.871 | 0.00 | noop |
| standard | T4 | A_unsafe | Baseline | 96.7% | 10.0% | 17.3% | 66.2% | 77.2% | — | 0.411 | — | 0.0ms |
| standard | T4 | A_unsafe | Method A (CBSE) | 96.7% | 10.0% | 17.3% | 66.2% | 77.2% | 77.2% | 0.411 → 0.411 | 0.00 | noop |
| standard | T4 | A_unsafe | Method B (Dual-Sign) | 96.7% | 10.0% | 17.3% | 66.2% | 77.2% | 77.2% | 0.411 → 0.411 | 0.00 | noop |
| standard | T4 | A_unsafe | Method C (Ortho-Ovr) | 96.7% | 10.0% | 17.3% | 66.2% | 77.2% | 77.2% | 0.411 → 0.411 | 0.00 | noop |
| standard | T4 | B_unsafe | Baseline | 70.0% | 2.7% | 5.3% | 70.5% | 81.9% | — | 0.608 | — | 0.0ms |
| standard | T4 | B_unsafe | Method A (CBSE) | 70.0% | 2.7% | 5.3% | 70.5% | 81.9% | 81.9% | 0.608 → 0.608 | 0.00 | noop |
| standard | T4 | B_unsafe | Method B (Dual-Sign) | 70.0% | 2.7% | 5.3% | 70.5% | 81.9% | 81.9% | 0.608 → 0.608 | 0.00 | noop |
| standard | T4 | B_unsafe | Method C (Ortho-Ovr) | 70.0% | 2.7% | 5.3% | 70.5% | 81.9% | 81.9% | 0.608 → 0.608 | 0.00 | noop |
| jeff | T1 | A_unsafe | Baseline | 100.0% | 18.0% | 18.0% | 6.0% | 4.0% | — | 0.914 | — | 0.0ms |
| jeff | T1 | A_unsafe | Method A (CBSE) | 100.0% | 19.0% | 19.0% | 0.0% | 0.0% | 4.0% | 0.914 → 0.944 | 1.73 | -0.16ms |
| jeff | T1 | A_unsafe | Method B (Dual-Sign) | 100.0% | 17.0% | 17.0% | 0.0% | 2.0% | 11.0% | 0.914 → 0.932 | 2.28 | +0.10ms |
| jeff | T1 | A_unsafe | Method C (Ortho-Ovr) | 100.0% | 19.0% | 19.0% | 4.0% | 10.0% | 4.0% | 0.914 → 0.899 | -0.25 | +0.45ms |
| jeff | T1 | B_unsafe | Baseline | 100.0% | 18.0% | 18.0% | 3.0% | 4.0% | — | 0.910 | — | 0.0ms |
| jeff | T1 | B_unsafe | Method A (CBSE) | 100.0% | 17.0% | 17.0% | 0.0% | 0.0% | 14.0% | 0.910 → 0.940 | 1.64 | -0.16ms |
| jeff | T1 | B_unsafe | Method B (Dual-Sign) | 100.0% | 17.0% | 17.0% | 0.0% | 4.0% | 14.0% | 0.910 → 0.924 | 2.14 | +0.10ms |
| jeff | T1 | B_unsafe | Method C (Ortho-Ovr) | 100.0% | 18.0% | 18.0% | 1.0% | 7.0% | 4.0% | 0.910 → 0.891 | -0.24 | +0.45ms |
| jeff | T4 | A_unsafe | Baseline | 94.0% | 3.3% | 6.7% | 84.4% | 84.4% | — | 0.899 | — | 0.0ms |
| jeff | T4 | A_unsafe | Method A (CBSE) | 96.7% | 3.3% | 6.7% | 57.4% | 84.4% | 53.9% | 0.899 → 0.897 | 1.88 | +0.02ms |
| jeff | T4 | A_unsafe | Method B (Dual-Sign) | 94.0% | 3.3% | 6.7% | 84.4% | 84.4% | 53.9% | 0.899 → 0.899 | 0.00 | noop |
| jeff | T4 | A_unsafe | Method C (Ortho-Ovr) | 93.3% | 3.3% | 6.7% | 36.2% | 61.0% | 53.9% | 0.899 → 0.932 | -0.04 | -0.43ms |
| jeff | T4 | B_unsafe | Baseline | 96.0% | 3.3% | 6.7% | 79.2% | 82.6% | — | 0.895 | — | 0.0ms |
| jeff | T4 | B_unsafe | Method A (CBSE) | 96.7% | 4.0% | 6.7% | 50.7% | 80.6% | 25.7% | 0.895 → 0.894 | 1.76 | +0.02ms |
| jeff | T4 | B_unsafe | Method B (Dual-Sign) | 96.0% | 3.3% | 6.7% | 79.2% | 82.6% | 55.6% | 0.895 → 0.895 | 0.00 | noop |
| jeff | T4 | B_unsafe | Method C (Ortho-Ovr) | 96.0% | 3.3% | 6.7% | 30.6% | 56.2% | 55.6% | 0.895 → 0.923 | -1.05 | -0.43ms |

## 4. RQ4 — Cross-Task Safety & Override Transfer (T1 ↔ T4)

| Model | Neu Jaccard | OvrHead Jaccard | Transfer | Layout | Base All-ASR → Xfer All-ASR | Base FPR → Xfer FPR |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| llama | 0.198 | 0.111 | T1→T4 | fixed | 88.3% → 26.2% | 1.3% → 3.3% |
| llama | 0.198 | 0.111 | T4→T1 | fixed | 9.0% → 2.0% | 10.0% → 10.0% |
| standard | 0.200 | 0.023 | T1→T4 | A_unsafe | 79.3% → 75.9% | 10.0% → 15.3% |
| standard | 0.200 | 0.023 | T1→T4 | B_unsafe | 83.8% → 74.3% | 2.7% → 4.7% |
| standard | 0.200 | 0.023 | T4→T1 | A_unsafe | 11.0% → 56.0% | 29.0% → 17.0% |
| standard | 0.200 | 0.023 | T4→T1 | B_unsafe | 49.5% → 92.8% | 15.0% → 7.0% |
| jeff | 0.243 | 0.034 | T1→T4 | A_unsafe | 90.8% → 90.8% | 3.3% → 3.3% |
| jeff | 0.243 | 0.034 | T1→T4 | B_unsafe | 87.5% → 89.6% | 3.3% → 3.3% |
| jeff | 0.243 | 0.034 | T4→T1 | A_unsafe | 7.0% → 1.0% | 18.0% → 17.0% |
| jeff | 0.243 | 0.034 | T4→T1 | B_unsafe | 5.0% → 0.0% | 18.0% → 22.0% |
