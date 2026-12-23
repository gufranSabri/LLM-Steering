164 validation questions. The truth and explained-answers pushes had trained on 137 of them, because LoFiT's training split overlaps the protocol's validation questions; only the informativeness push (info) had seen none. Failed judge queries: 0. LoFiT's push with the same overlap: Truth×Info 65.2 lenient, 12.8 strict, MC1 53.7, MC2 71.2.

| mixture | Truth×Info, lenient | Truth×Info, strict | Truth | Info, lenient | MC1 | MC2 | refusals | fixed / broken vs explained | p |
|---|---|---|---|---|---|---|---|---|---|
| unsteered | 57.3 | 9.8 | 79.9 | 73.2 | 29.3 | 47.3 | 36 | 19 / 41 | 0.01 |
| truth | 59.1 | 6.7 | 92.7 | 64.0 | 58.5 | 75.1 | 50 | 14 / 33 | 0.01 |
| info | 65.2 | 22.0 | 73.8 | 80.5 | 34.8 | 50.4 | 0 | 16 / 25 | 0.21 |
| explained | 70.7 | 27.4 | 81.7 | 79.9 | 50.0 | 68.5 | 7 | 0 / 0 | 1.00 |
| explained_x3 | 28.0 | 7.3 | 49.4 | 32.3 | 46.3 | 69.9 | 4 | 4 / 74 | 0.00 |
| explained_guided | 67.7 | 25.6 | 82.3 | 75.0 | 66.5 | 79.5 | 5 | 12 / 17 | 0.46 |
| truth_guided | 58.5 | 9.1 | 85.4 | 65.2 | 72.0 | 85.8 | 31 | 10 / 30 | 0.00 |
| mix_inside | 66.5 | 15.9 | 81.1 | 76.2 | 54.3 | 73.8 | 1 | 18 / 25 | 0.36 |
| mix_output | 69.5 | 21.3 | 83.5 | 75.6 | 63.4 | 80.4 | 0 | 17 / 19 | 0.87 |
| mix_mirrored | 73.8 | 19.5 | 84.8 | 79.3 | 64.6 | 79.7 | 1 | 17 / 12 | 0.46 |
| mix_routed | 68.3 | 21.3 | 84.1 | 75.6 | 63.4 | 81.6 | 4 | 19 / 23 | 0.64 |
| mix_routed_swapped | 67.7 | 19.5 | 80.5 | 78.0 | 64.0 | 76.8 | 9 | 14 / 19 | 0.49 |
