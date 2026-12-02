**Trained on clean.** Held-out hit rate, mean of 3 training seeds × 100 test seeds (seed min-max in brackets).

| method | clean | indep25 | L4 bursts | L8 bursts |
|---|---|---|---|---|
| Uniform | 0.320 (0.22-0.48) | 0.203 (0.18-0.22) | 0.253 (0.21-0.34) | 0.280 (0.21-0.40) |
| PER | 0.300 (0.25-0.35) | 0.220 (0.15-0.26) | 0.247 (0.19-0.28) | 0.267 (0.24-0.30) |
| Mixture | 0.213 (0.06-0.45) | 0.250 (0.18-0.34) | 0.213 (0.14-0.35) | 0.207 (0.09-0.38) |
| Grouped | 0.300 (0.25-0.35) | 0.220 (0.15-0.26) | 0.247 (0.19-0.28) | 0.267 (0.24-0.30) |
| Random agent | 0.070 | 0.070 | 0.070 | 0.070 |

**Trained on burst25_L4.** Held-out hit rate, mean of 3 training seeds × 100 test seeds (seed min-max in brackets).

| method | clean | indep25 | L4 bursts | L8 bursts |
|---|---|---|---|---|
| Uniform | 0.197 (0.17-0.25) | 0.183 (0.15-0.21) | 0.187 (0.16-0.23) | 0.177 (0.16-0.20) |
| PER | 0.187 (0.15-0.22) | 0.143 (0.09-0.23) | 0.163 (0.11-0.23) | 0.170 (0.12-0.21) |
| Mixture | 0.183 (0.14-0.21) | 0.173 (0.13-0.20) | 0.183 (0.12-0.22) | 0.167 (0.10-0.20) |
| Grouped | 0.243 (0.17-0.29) | 0.223 (0.14-0.31) | 0.217 (0.15-0.28) | 0.217 (0.15-0.26) |
| Random agent | 0.070 | 0.070 | 0.070 | 0.070 |

Grouped and PER are identical when trained on clean (no outage transitions, one group).
