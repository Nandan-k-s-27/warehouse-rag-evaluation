**Development questions** (30)

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | Wrongly declined | p95 latency | Cost per answer |
|---|---|---|---|---|---|---|---|---|---|
| Words only | 12/18 (44% to 84%) | 0.574 | 8/18 (25% to 66%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 6/25 (12% to 43%) | 2250 ms | $0.0000 |
| Vectors only | 18/18 (82% to 100%) | 0.917 | 12/18 (44% to 84%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 1547 ms | $0.0000 |
| Hybrid | 17/18 (74% to 99%) | 0.737 | 9/18 (29% to 71%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 4/25 (6% to 35%) | 1348 ms | $0.0000 |
| Hybrid and reranker | 17/18 (74% to 99%) | 0.854 | 12/18 (44% to 84%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 2844 ms | $0.0000 |
| Correct sources given | n/a | n/a | 13/18 (49% to 88%) | 6/6 (61% to 100%) | 3/3 (44% to 100%) | 3/3 (44% to 100%) | 1/25 (1% to 20%) | 572 ms | $0.0000 |

**Held-out questions** (20)

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | Wrongly declined | p95 latency | Cost per answer |
|---|---|---|---|---|---|---|---|---|---|
| Words only | 12/12 (76% to 100%) | 0.836 | 6/12 (25% to 75%) | 4/4 (51% to 100%) | 1/2 (9% to 91%) | 2/2 (34% to 100%) | 2/16 (4% to 36%) | 1042 ms | $0.0000 |
| Vectors only | 12/12 (76% to 100%) | 1.000 | 6/12 (25% to 75%) | 4/4 (51% to 100%) | 1/2 (9% to 91%) | 2/2 (34% to 100%) | 2/16 (4% to 36%) | 1443 ms | $0.0000 |
| Hybrid | 12/12 (76% to 100%) | 0.944 | 7/12 (32% to 81%) | 4/4 (51% to 100%) | 1/2 (9% to 91%) | 2/2 (34% to 100%) | 2/16 (4% to 36%) | 1325 ms | $0.0000 |
| Hybrid and reranker | 12/12 (76% to 100%) | 0.861 | 6/12 (25% to 75%) | 4/4 (51% to 100%) | 1/2 (9% to 91%) | 2/2 (34% to 100%) | 2/16 (4% to 36%) | 2694 ms | $0.0000 |
| Correct sources given | n/a | n/a | 7/12 (32% to 81%) | 4/4 (51% to 100%) | 2/2 (34% to 100%) | 2/2 (34% to 100%) | 2/16 (4% to 36%) | 386 ms | $0.0000 |
