# Effect of the temperature preference

All 288 simulations completed 96 optimizations, retained the hard thermal constraints and ended at SOC 0.5 without a trip. The 96 baseline repeats matched the recorded day costs, non-timing interval data and solver checks exactly. The maximum rainflow gap was 9.96834 × 10⁻⁷ USD. Recomputing realized costs from grid energy, shortfall and the two wear traces agreed within 1.14 × 10⁻¹³ USD.

## Daily cost

The differences below are Full spatial minus IR mean, in USD per evaluated day. Each estimate uses 12 dates after pairing and averaging two noise seeds within each date. The intervals are descriptive 95% date-bootstrap intervals for the mean.

| Weight in USD/(K h) | Regime | Mean | Interval | Positive / negative / zero dates |
|---:|---|---:|---|---|
| 0 | Ordinary | −4.545e−9 | [−1.360e−8, 0] | 1 / 3 / 8 |
| 0 | Heatwave and response | +6.545e−7 | [−1.819e−12, +1.963e−6] | 2 / 1 / 9 |
| 0.02 | Ordinary | +4.508e−5 | [−3.111e−7, +1.342e−4] | 4 / 1 / 7 |
| 0.02 | Heatwave and response | +2.886e−5 | [−3.942e−5, +1.299e−4] | 3 / 4 / 5 |
| 0.04 | Ordinary | −2.312e−4 | [−6.904e−4, +1.082e−7] | 2 / 3 / 7 |
| 0.04 | Heatwave and response | +1.071e−3 | [−2.837e−4, +3.506e−3] | 1 / 5 / 6 |

Each median was zero. The means depended on the penalty and individual dates. At 0.04 under heatwave and response, 1 September 2017 contributed +0.014037 USD after averaging seeds. The other 11 dates averaged −0.000108 USD. The full 12-date analysis retains that observation. These results leave the relative economic advantage unresolved within this synthetic exercise.

## Action size

At the baseline weight, 22 of 108 selected common-history commands differed by more than 0.0001 kW. Only two exceeded 0.1 kW and none exceeded 0.2 kW. The largest change was 0.18419 kW, equivalent to 0.04605 kWh over 15 minutes. On independently evolving closed-loop histories, each regime had 29 of 2,304 differences above 0.0001 kW and two above 1 kW. The largest change was 2.33265 kW. The two designs sample different settings and moments.

With zero temperature weight, both heatwave differences above 0.0001 kW occurred on 1 November 2017 at seed 41. Charging shifted between 02:30 and 05:00 UTC by equal and opposite 17.24427 kW. The paired day had an absolute energy difference of 8.62214 kWh summed across intervals, a signed difference of zero and a cost difference of +0.00001571 USD. Both modes had planned thermal margins above 49 °C at both times. Action magnitude alone cannot establish a binding thermal constraint or material savings.
