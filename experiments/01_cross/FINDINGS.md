# What the two actions cost under each receiver's own plan

The 108 replayed IR-minus-Full action and minimum-margin differences exactly match the archived columns. Of the 22 action differences exceeding 0.0001 kW, 18 coincided with a binding predicted end-of-step junction temperature under both interfaces. Only two bound the first step. The other 16 bound later steps. Neither interface had an active short-time bound in those 22 cases. Across the entire selected sample, 92 moments already had an active bound. The action-change counts were 18/92 with and 4/16 without activation.

| Hard bounds | Donor → receiver | Worse | Infeasible | Near | Unresolved |
|---|---|---:|---:|---:|---:|
| On | IR → Full | 19 | 0 | 3 | 0 |
| On | Full → IR | 17 | 2 | 3 | 0 |
| Off | IR → Full | 11 | 0 | 11 | 0 |
| Off | Full → IR | 12 | 0 | 10 | 0 |

With hard bounds, 17 moments showed a worse action in both directions, two showed one worse and one infeasible direction, and three were near-equivalent in both directions. The 36 worse directions had numerical lower estimates of 1.039e-6 to 4.104e-4 USD per planning window. For the two infeasible Full-to-IR transfers (cells 42 and 45), throughput must be at least the magnitude of fixed net power. Evaluating the increasing piecewise-linear loss envelope at this minimum already gives IR first-step junction predictions of 107.0242 and 107.0485 °C. A future decision cannot repair those violations.

Removing the bounds while retaining the soft penalty left 12 action differences in the same 22 moments. Eight of the 19 moments with worse or infeasible transfers became near-equivalent in both directions. Eleven remained worse in both directions, including the four originally slack cases. One previously near-equivalent moment became worse in one direction. Across all 108 moments one new action difference also appeared, bringing the no-bound count to 13. That extra difference was near-equivalent in both directions.

All 432 directional decisions agreed between the original settings and both tighter methods. Six infeasible calls represented two distinct transfers under three solver settings. The other 2,694 calls returned optimal status. One Full free plan outside the original 22 (cell 64) had a directly recomputed equality residual of 1.083e-9 at each tight setting. Four additional solves without presolve reduced the maximum direct residual to 1.78e-13 or less, with the same near-equivalence decision. No result establishes which interface yields a better physical action or a lower realized daily cost.

A second complete run in the recorded environment reproduced the SHA-256 digests of all ten files under results/.
