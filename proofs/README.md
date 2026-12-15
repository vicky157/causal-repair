# What follows from simultaneous coverage?

From the repository root, run the following with Lean 4.19.0. Only the standard library is needed.

```sh
lean proofs/Repair.lean
```

[Repair.lean](Repair.lean) starts with an assumption. In every stratum, the baseline and candidate
harm intervals both cover their true risks. Each stratum has a joint distribution over the two binary
potential harms. The dependence between them is unrestricted.

- `covered` bounds newly induced harm, prevented harm, and the change in average risk.
  `net_change` equates this change to induced minus prevented harm.
- `sharp` constructs witnesses for each endpoint separately, given only the marginal intervals.
  A single joint distribution need not attain every endpoint together.
- `selected` proves the bounds still hold when adding up effects across any subset switched to the
  candidate. Unswitched strata contribute zero. `change_identity` connects that sum to the difference
  between policy and baseline risks.
- `safe_switch` proves that if every switched stratum has candidate upper risk at most baseline lower
  risk, average harm cannot increase under any mixture of the covered strata. This still permits harm
  to some individuals.

All arithmetic is exact for rational inputs. Use a common positive denominator `s` for all probability
masses and interval endpoints. Row weights are nonnegative integers. To interpret weighted totals as
population averages, divide by `s` times the sum of **all** weights, which must be positive.

The proof assumes coverage and stable within-stratum potential outcomes. It does not establish those
assumptions, a confidence level, correct randomization, or the numerical behavior of the Python code.
