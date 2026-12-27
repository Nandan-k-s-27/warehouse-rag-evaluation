**Development questions** (30)

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | Wrongly declined | p95 latency | Cost per answer |
|---|---|---|---|---|---|---|---|---|---|
| Words only | 12/18 (44% to 84%) | 0.577 | 8/18 (25% to 66%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 6/25 (12% to 43%) | 1197 ms | $0.0000 |
| Vectors only | 18/18 (82% to 100%) | 0.917 | 12/18 (44% to 84%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 1327 ms | $0.0000 |
| Hybrid | 17/18 (74% to 99%) | 0.737 | 9/18 (29% to 71%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 4/25 (6% to 35%) | 1319 ms | $0.0000 |
| Hybrid and reranker | 17/18 (74% to 99%) | 0.825 | 12/18 (44% to 84%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 3854 ms | $0.0000 |
| Correct sources given | n/a | n/a | 13/18 (49% to 88%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 447 ms | $0.0000 |
