| Rule | Parameters (tuned on tuning half) | Tuning acc | Tuning FAR | Tuning near-miss accepted | Meets adoption criteria | Final acc (info only) | Final FAR (info only) | Final near-miss accepted (info only) |
|---|---|---|---|---|---|---|---|---|
| A_baseline | {"t": 0.805} | 76.3% | 8.5% | 4/25 | n/a (reference) | 76.7% | 10.6% | 4/25 |
| B_agree | {"t": 0.5} | 77.6% | 6.4% | 3/25 | True | 77.3% | 4.3% | 2/25 |
| C_v2floor | {"t": 0.5, "s": 0.58} | 79.0% | 8.5% | 4/25 | False | 75.3% | 10.6% | 4/25 |
| D_margin | {"t": 0.805, "m": 0.0} | 76.3% | 8.5% | 4/25 | False | 76.7% | 10.6% | 4/25 |
