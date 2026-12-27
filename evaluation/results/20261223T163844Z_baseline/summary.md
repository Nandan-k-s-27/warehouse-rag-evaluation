**Development questions** (30)

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | Wrongly declined | p95 latency | Cost per answer |
|---|---|---|---|---|---|---|---|---|---|
| Words only | 10/18 (34% to 75%) | 0.503 | 2/18 (3% to 33%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 13/25 (34% to 70%) | 924 ms | $0.0000 |
| Vectors only | 18/18 (82% to 100%) | 0.917 | 3/18 (6% to 39%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 12/25 (30% to 66%) | 425 ms | $0.0000 |
| Hybrid | 15/18 (61% to 94%) | 0.631 | 3/18 (6% to 39%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 12/25 (30% to 66%) | 406 ms | $0.0000 |
| Hybrid and reranker | 18/18 (82% to 100%) | 0.866 | 3/18 (6% to 39%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 12/25 (30% to 66%) | 1404 ms | $0.0000 |
| Correct sources given | n/a | n/a | 3/18 (6% to 39%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 12/25 (30% to 66%) | 96 ms | $0.0000 |
