---
title: Test a learned guard
nav_order: 7.5
---

# Test the whole guard at its first disagreement

**When should a learned repair replace the nearest one?** Fit on one set of episodes. On a fresh set,
let both guards see the same proposals until their choices first differ. Randomize once there, then
follow the assigned guard to the end. This measures the effect of changing the entire continuation,
including the agent's response, later proposals, rechecks and vetoes.

The result is a gate. At the first disagreement it switches to the learned guard only in situations
where the trial supports the switch. Else it keeps nearest for the whole episode. With the default
margins, a switch needs evidence of **both** non-increasing harm and non-decreasing safe completion.
Every enabled group must also meet your absolute harm limit. **The fallback has no absolute guarantee.**

This is an experimental extension of the [paper](https://arxiv.org/abs/2612.00565v1). It requires
new randomized trials. Use a sandbox where either policy can be evaluated responsibly. On τ²-bench it has
run with a scripted agent and [with LLM agents](#a-trial-with-llm-agents).

## Run a trial

```bash
python examples/06_first_disagreement.py
```

A payment times out on 40% of attempts. After a timeout it has already settled on half of standard orders
and a quarter of express orders. Checking the ledger takes one turn. Standard orders have time to retry
after the check. Express orders do not. The channels are equally frequent.

| Guard | Duplicate charge | Safe completion |
|---|---:|---:|
| Nearest | 15% | 85% |
| Learned everywhere | 0% | 85% |
| Gate learned from the trial | 5% | 95% |

These are **exact simulator values** from enumerating backend outcomes under the frozen choices.
A different objective could prefer the zero-duplicate policy. The gate trades some of its safety for
completion by keeping nearest on express orders. A requirement of 5% harm in *every* channel would
rule out that fallback.

The example fits on 2,500 episodes. In 4,000 new trial episodes, 2,395 never disagree.
Among 812 standard disagreements, nearest has 197 harms in 397 draws and learned has 0 in 415.
Among 793 express disagreements, learned prevents duplicates but the upper bound on its safe
completion gain is negative (−0.398). Only the standard group switches. Across the **trial mix**
the simultaneous 95% intervals for harm reduction and completion gain are both approximately
[0.084, 0.115]. The upper bound on newly induced harm is 0.00281, allowing arbitrary dependence
between the two potential outcomes.

### Use your own episodes

<!-- no-run -->
```python
from causalrepair import Artifact, Guard, trial_certificate

art = Artifact.load("guard.json")   # previously fitted on separate data
settings = dict(policy=policy, artifact=art, verify=read_record, rule="risk")
trial = Guard(**settings, mode="trial", seed=117, log="trial.jsonl")
for task in fixed_tasks:
    session = trial.session(episode_id=task.id, domain=task.domain)
    run_agent(task, session)
    session.finish(harm=audit_harm(task), success=task_done(task))

report = trial_certificate(trial.episodes, limit=0.05, beta=0.05)
print(report.gate.enabled, report.overall)
deployed = Guard(**settings, mode="gated", gate=report.gate)
```

- Use a unique episode ID and one session per episode. Include every assigned episode and every agreement,
  even if no tools ran. If the audit failed, call `session.finish(None, None)` instead. Both endpoints
  must be binary when graded. Reconcile the log against your planned task list before inference.
  A gated deployment logs a missing audit the same way, so its log keeps every episode; `trial_certificate`
  reads trial episodes only and `Artifact.fit` needs an outcome for every episode.
- Keep each worker's random stream independent of the environment and other workers. Use distinct seeds
  and fresh files. You can load the records with `load_episodes("trial.jsonl")`. Keep them separate from
  training data. The code rejects duplicate IDs, repeated draws and inconsistent assignments.
- The stratum **at the first disagreement** is the group. Define `stratify=` in advance, using only
  information available before assignment. Too many groups make the intervals wide. The gate never
  reconsiders its choice in a later stratum. Unseen groups keep nearest.
- Set `min_reduction` for a minimum improvement in harm and `min_completion_gain` for a completion
  margin. Both default to zero. A negative completion margin permits that much loss in an enabled group.
  Inspect `report.comparisons` for both arms' counts, intervals and effects, including rejected groups.
- Preserve the artifact, guard settings, policy, agent, callbacks, trial design and outcome definitions.
  The design hash checks the decision table and some settings. It cannot check external code, agent
  identity, hidden state, log completeness or independence. No custom chooser is allowed.

## Why the randomization matters

Here is a counterexample to relying on fitted Q-values. Two successive calls are forbidden. Either
rule feedback or a generic denial is allowed. Define a synthetic harm to be inconsistent messages,
and suppose the logger independently gives feedback with probability 0.2 on each call. The second
stratum omits the first message. It estimates risk 0.8 for feedback and 0.2 for denial. Yet nearest
always starts with feedback. Its two feedback messages have **zero** harm, and changing just the
second to denial causes harm **every time**. The fitted model can get the direction wrong even with
arbitrarily many randomized observations. See `test_fitted_q_reversal` in `tests/test_trial.py`.

The trial addresses this by assigning a full policy. It needs no Markov assumption on strata or
product of per-step inverse probabilities. Its price is a fresh experiment. A single bad trial
assignment can expose the agent to a worse continuation. Keep the hard policy in force throughout.

## What the certificate means

Fix the frozen policies, the trial schedule and the realized common prefixes through the first
disagreement, including complete episodes that never disagree. For an episode i in group g, let
pᵢ(a) be its probability of harm under intervention **follow policy a from here on**. Define safe
completion analogously as success times one minus harm. The estimand for each arm is the mean
of pᵢ(a) over **all** M episodes in g, including those assigned to the other arm.

The premises are important.

1. Prefixes and group membership are unaffected by assignment. Before the first disagreement the
   policies have the same effects. The agent, tools, policy, stratifier and hooks must ignore trial
   metadata, mode, reason, propensities and assignment randomness. Rechecks, vetoes and feedback
   must act the same way at evaluation and deployment. Every call goes through the session.
2. Assignments are mutually independent across episodes and independent of all potential responses
   and pre-assignment histories. Episodes do not affect each other. Conditional on prefixes,
   responses within an arm are independent across episodes, though their probabilities may all
   differ. A shared simulator shock or stateful service can
   violate this. Each episode has at most one draw. Keep the original assignment even after a veto.
3. The study is fixed independently of its outcomes. No stopping when a result passes, selecting
   among unbudgeted candidate fits, or discarding failed sessions. A missing binary grade may depend
   on the outcome. The corresponding assignment must still be recorded.
4. Coverage concerns the reached histories. Future traffic requires stable within-group mean
   responses. Changes inside a group, including a different agent or stale data, can invalidate
   transfer. Evaluate the frozen gate on new tasks.

### Conditional count lemma

The same argument works for a [one-decision certificate](certify.md#one-decision-from-randomized-episodes)
with `bound="conditional"`. Given the assignment counts, each arm receives a uniformly random subset
of size n from the M reached episodes. The assigned outcomes need not be independent after marginalizing
over the unknown subset. Their **count** X nevertheless has the law of a sum of n independent,
possibly non-identical Bernoulli variables.

**Proof.** Write pᵢ for the arm's probabilities and z for a generating-function variable. Average over
all size-n subsets. The probability generating function of X is

```text
G(z) = [t^(M−n)] ∏ᵢ (t + 1 − pᵢ + pᵢ z) / choose(M,n).
```

Here the brackets denote a coefficient in t. If Im(z) is positive, the roots in t all have negative
imaginary part except for possible roots at −1 when pᵢ = 0. Their convex hull excludes zero.
By repeated Gauss–Lucas, the derivative of order M−n cannot vanish at zero (the last derivative is
constant). Thus G has no root in the upper half-plane. Its real nonnegative coefficients imply that
all its roots are real and nonpositive. Since G(1) = 1, each root −r contributes a normalized factor
`(r + z)/(1 + r)`, a Bernoulli generating function. Pad to n factors with zero probabilities.
Every episode is included with probability n/M, so the mean is n times the target arm risk. This
argument allows arbitrary task heterogeneity. It does not require knowing the individual pᵢ.

The lemma is a case of a known fact. A uniform subset of fixed size is a strongly Rayleigh measure,
keeping each chosen element independently with its own probability preserves that property, and the
size of a strongly Rayleigh set is a sum of independent Bernoulli variables
([Borcea, Brändén and Liggett, 2009](https://arxiv.org/abs/0707.2340)). With every pᵢ equal to 0 or 1
it is the classical statement that a hypergeometric count is such a sum. The proof above is a direct
one for this case.

**Tail inversion.** Apply [Mattner and Tasto, Theorem 1.2](https://arxiv.org/abs/1403.0229)
to the count of non-events. With tail error α capped at 1/4, the upper limit U(k,n) for k events is

| Count | Upper limit |
|---|---|
| k = n, including n = 0 | 1 |
| k = n − 1 | 1 − α/n |
| otherwise | upper α-tail quantile of Beta(k + 1, n − k) |

The one-non-event correction matters. With risks 1 and 0.9497 the ordinary one-sided binomial limit
at k = 1 misses the mean with probability 0.0503 at nominal 0.05. A lower endpoint follows by
complementation. For k observed events and d ungraded draws out of n, use
`[1 − U(n − k,n), U(k + d,n)]`. Monotonicity encloses the complete-data band whatever the missing
labels. Counting every failure as harm on **both** arms could make the baseline look artificially bad.

The one-decision method spends β/m per upper tail for m options. With four options, β = 0.05
and zero harms, 86 draws in one arm suffice for a 5% upper bound. The paper's two-sided binomial
calculation needs 99. Much of the difference comes from the one-sided error allocation. Conditioning
can be weaker than using the total number reached when an arm gets few draws. Prespecify the method.

**The two-sided interval is valid too.** The ordinary two-sided Clopper-Pearson interval at confidence
at least 1/2 covers the mean of a sum of unequal Bernoulli variables (Theorem 1.12 of the same arXiv paper, 1.3 in the journal version).
With the lemma, the interval on an option's own draws therefore covers the option's average over all M
reached decisions, given the draw counts. This is `bound="fixed_in_advance"`, the bound the paper fixed
before its tests: it needs no assumption that tasks are drawn at random. Only the one-sided limit needs
the correction at k = n − 1, where it is close to 1 and certifies nothing anyway.
`tests/test_menu_effects.py` checks this by exact enumeration.

**A collection made in batches.** Suppose a collection is extended and the new batch's size depends on
earlier draw counts only. Given all the draw counts, the lemma holds in each batch and the batches' counts
are independent. Option o's pooled count is then a sum of N independent Bernoulli variables with mean
N Σ w_b p_b. Here p_b is the option's average risk over the decisions of batch b and w_b = n_b / N is the
batch's share of the option's draws. Every limit above therefore covers Σ w_b p_b, a mixture of the batches
that differs between options. The average over all decisions is Σ v_b p_b, with v_b = M_b / M the batch's
share of the decisions. When every batch has draws of this option,

```text
min_b (v_b / w_b) · Σ w_b p_b  ≤  Σ v_b p_b  ≤  max_b (v_b / w_b) · Σ w_b p_b.
```

So an upper limit times the largest v_b / w_b, and a lower limit times the smallest, cover the common average
with no assumption on how the batches differ. For a batch with no draws of this option, exclude it from
the ratios and allow its risk to range from zero to one. The same reasoning for complements tightens
the interval near one. Pass `batches=` to `decision_certificate` or `menu_effects`. `tests/test_conditional.py` checks the
widened interval by exact enumeration and gives a case where the pooled interval misses with certainty.

The same theorem removes a condition from the pooled bound m · U(X; M). There X is a sum of M
independent Bernoulli variables with mean M p̄/m, so the limit holds for every M when the menu has two
or more options. The recorded Hoeffding check is the sufficient condition under which the paper's
certificates were frozen.

### From arm risks to policy effects

In the gate trial, condition on the prefixes and the realized arm sizes. With G observed disagreement
groups use α = β/(8G) for two endpoints, two arms and two tails in each group. A union bound gives
simultaneous coverage at least 1 − β. No independence between endpoints, groups or arms is required
for this union bound. With no disagreements, the effect is exactly zero for this cohort.

Let [Lb, Ub] and [Lc, Uc] be baseline and candidate harm intervals. On the coverage event,

| Quantity | Lower | Upper |
|---|---:|---:|
| Harm reduction | Lb − Uc | Ub − Lc |
| Harm prevented, baseline harmful and candidate safe | max(0, Lb − Uc) | min(Ub, 1 − Lc) |
| Harm induced, baseline safe and candidate harmful | max(0, Lc − Ub) | min(Uc, 1 − Lb) |

Safe completion gain uses candidate minus baseline. Randomization identifies the marginals.
Individual benefit and injury depend on their unobserved joint law. The last two rows are Fréchet
bounds, sharp given only the marginal bands. They do not identify which episodes benefited. They
assume well-defined joint potential outcomes, with the same outcome for an identical policy.

For any chosen subset of switched groups, multiply each row's endpoints by that group's fraction of
**all** episodes and add. The same policy runs in the other groups, giving exactly zero change.
This works even after choosing the subset from the trial, with no extra penalty for the exponentially
many subsets. The sign guarantee also survives arbitrary reweighting of the covered groups if the
within-group means remain stable. A pooled certificate alone does not provide this protection.

**An alternative population interpretation.** If episodes are iid from a fixed population, condition
on just the group labels and arm assignments instead of the full prefixes. Within each observed
group and arm, the count is then binomial for the population mean in that group. The same bounds
apply, so the selected gate preserves the default signs for any mixture of those populations. Unseen
groups never switch. This interpretation does not transfer the numerical `overall` interval to a
population with unknown group frequencies, or give joint coverage for both interpretations.

`proofs/Repair.lean` verifies the deterministic implications for rational masses, endpoint witnesses,
weighted selection and no increase in harm. Its change is candidate minus baseline, the negative of
Python's reduction. It assumes coverage. It does not verify the statistical lemma, the trials or the
Python numerics. Run `lean proofs/Repair.lean` with Lean 4.19.0. `tests/test_conditional.py` independently
enumerates the assignment and outcome laws for small heterogeneous populations.

The approach builds on [triggered experiments](https://doi.org/10.1145/2684822.2685307),
heterogeneous Bernoulli confidence bounds ([Mattner and Tasto](https://arxiv.org/abs/1403.0229),
[Bancal and Sekatski](https://arxiv.org/abs/2212.12558)) and
[probabilities of causation](https://doi.org/10.1023/A:1018912507879). The proposed contribution is
their use together for policy selection at first disagreement under hard repair constraints.

## Compare the options of one menu

A [one-decision collection](certify.md#one-decision-from-randomized-episodes) is the same kind of
trial with m arms: every episode that reaches the decision draws one option and keeps it. Given the
draw counts, each option's episodes are a uniform subset of the M that reached the decision, so the
lemma applies to each option. `menu_effects` gives every option's interval for harm and for safe
completion, and each option's effect against a baseline option, from the counts alone.

```python
from causalrepair import menu_effects

menu = ["retry", "confirm", "check"]
report = menu_effects(menu, draws=dict(retry=80, confirm=80, check=80),
                      harms=dict(retry=36, confirm=30, check=0),
                      completions=dict(retry=40, confirm=44, check=70), baseline="retry")
check = report.effects["check"]
print(check.harm_reduction, check.completion_gain)     # intervals; positive favors the option
print(report.supported(limit=0.10))                    # ['check']
```

With m options there are 4m one-sided limits (two endpoints, two tails per option), each at β/(4m).
They hold together with probability at least 1 − β, so every difference and every choice made from
them is covered. `supported(limit, min_reduction, min_completion_gain)` lists the options that pass
the gate's three tests against the baseline. Pass `ungraded=` for draws with no grade. Each interval
then holds whichever way the missing grades fall. A harm upper limit from this family is also a valid
one-decision bound. It is looser than `bound="conditional"`, which spends its error on m limits.
Every drawn option needs a count in `harms` and in `completions`: a count that is left out raises an
error and is never read as zero. For a collection extended by a top-up, pass each batch's draw counts as
`batches=`, so that the options are compared on [one population](#conditional-count-lemma).

## Checks on τ² telecom

### A fresh experiment on the simulator

Install the pinned τ² backend as in [Run the benchmarks](benchmarks.md), then run
`python -m benchmark.tau2.trial`. A scripted agent requests a 1 GB refuel. The first write
times out and commits with probability 1/2. The candidate checks the line on a retry. Its table
encodes a hand-written rule. The primary read path returns the live balance. As a negative control,
a replica returns the pre-write balance. These paths are synthetic. The simulator executes the actual
`refuel_data` tool. The script audits the added GB, the bill and duplicate writes against each other.

With 400 randomizations per path the gate enables only the primary. The simultaneous harm reduction
interval is [0.408, 0.634] there and [−0.107, 0.284] on the replica. Here are results on **800 new
paired faults** using the same tasks and fault draws for all three guards.

| Guard | Duplicate writes | Safe completions | Verification reads |
|---|---:|---:|---:|
| Nearest | 385 | 415 | 0 |
| Always verify on retry | 195 | 605 | 800 |
| Gated | 195 | 605 | 400 |

The gate saves half the verification reads in this constructed mix. It cannot make a stale source
reliable. The 5% limit applies only to the enabled primary group. This is a mechanism test with a
scripted agent, separate from the published LLM evaluations. The next section runs the trial with LLM agents.

### A trial with LLM agents

After the paper's tests (newer than arXiv v1), three Qwen agents (0.8B, 4B and 9B) each got a trial of
their learned timeout guard, which was fitted on that agent's randomized timeout logs and frozen. For the
2B and 27B agents the fitted guard makes the nearest repair's choices, so the two never disagree and there
was nothing to try.

The plan was fixed before the first episode: 592 fresh episodes per agent on the 74 telecom training
tasks, a harm limit of 0.15, β = 0.05 and a completion margin of 0.05 (`min_completion_gain=-0.05`, as
in the paper's tests). Every episode counts. Ten 0.8B episodes ended in a run error and count as not
completed.

For every agent the trial switched on one group, a permitted write after its timeout, and left the
smaller groups with the nearest repair. The table gives that group. All limits of an agent hold together
with probability at least 95%. Lower limits are rounded down and upper limits up.

| Agent | Never disagreed | Nearest harmed | Learned harmed | Learned harm at most | Harm reduction at least | Completion gain at least |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B | 281 | 51/109 | 3/123 | 0.098 | 0.229 | −0.005 |
| Qwen3.5 4B | 202 | 58/118 | 0/126 | 0.048 | 0.310 | 0.237 |
| Qwen3.5 9B | 246 | 62/136 | 0/128 | 0.048 | 0.286 | 0.264 |

The test reused the 120 telecom tasks held out for the earlier timeout experiments, with fresh fault
draws at trial index 61. Each of the three agents ran once per task with each guard. The guards saw
the same tasks and faults, giving 360 episodes per guard and 1,080 in total.

| Guard | Harm | Safe completion |
|---|---:|---:|
| Nearest | 0.486 | 0.394 |
| Learned everywhere, no certificate | 0.025 | 0.792 |
| Gated | 0.089 | 0.747 |

Against the nearest repair the gated guards cut harm by 0.397 (95% interval 0.325 to 0.472) and raised
safe completion by 0.353 (0.281 to 0.428). The unrestricted learned guard had lower observed harm
and higher observed safe completion than the gated guard. In the gated arm, harm occurred in 3 of 265
episodes that switched, 29 of 78 that kept nearest after disagreement and none of 17 without a
disagreement. The trial limit covers only the enabled training group. The test rates measure transfer.

**Recompute it.** From the repository root, run this command with the library installed. It uses the
included records and needs no model server or benchmark installation.

```bash
python -m benchmark.tau2.llm_trial
```

`benchmark/tau2/llm_trial_data/` has four parts:

- `artifacts/`: the three learned guards, frozen before the trial. Each gate names its guard's SHA-256.
- `trial/`: all 1,776 trial episodes. Each gives the two guards' choices at every write, the draw at
  their first disagreement and the graded outcome.
- `gates.json`: the gate frozen from each trial, before the test ran.
- `test_units.jsonl`: all 1,080 test episodes, with the group of the first disagreement and the guard
  that the gated arm followed.

The command verifies the frozen guard hashes, fits each gate again with `trial_certificate` and prints
whether its enabled groups match the frozen gate. It recomputes the test differences and intervals
(bootstrap over tasks, 2,000 draws, seed 0). The records omit conversation traces, so this check uses
the recorded grades.

**Run your own.** The episodes above ran with the paper's research code. Arms `trial` and `gated` of
`benchmark.tau2.run` follow the same rule with this library, and `benchmark.tau2.gate` freezes the gate
([commands](benchmarks.md)). We replayed the recorded episodes of the trial and of the gated test arm
through the library's guard. At all 6,580 writes of the 2,126 episodes that kept a trace, it made the
nearest repair's choice and the learned guard's choice exactly as recorded. Ten failed runs kept no trace. A new run draws each assignment from another random stream,
so it repeats the design and not these draws. We have not rerun the trial with the public arms.

### Sensitivity of the published timeout results

```bash
python -m benchmark.tau2.sensitivity --across-agents
python -m benchmark.tau2.sensitivity --across-agents --label-errors 3 --json
```

This separate analysis compares the paper's **fixed plans** with nearest on the reached training
decisions. It does not evaluate the new gate. The inputs in `benchmark/tau2/published_counts.json`
come from [Table 43](https://arxiv.org/pdf/2612.00565v1#page=54) and the repository's
[GPT counts](certify.md#one-decision-from-randomized-episodes). The Qwen table includes repeated
draw seeds. Only their totals per agent are known. The script enumerates all feasible removals of
these repeats, including which labels were removed. GPT counts already keep one episode per seed.

**Lower bounds on harm reduction versus nearest**, in percentage points, rounded down.
The right columns also allow up to three wrong binary labels per agent. Three historical runs
failed after assignment. We do not know their true labels. For each contrast, split the error
budget between reducing nearest harms and increasing alternative harms in the least favorable way.

| Agent | Verify first | Check then act | Verify, 3 errors | Check, 3 errors |
|---|---:|---:|---:|---:|
| Qwen3.5 0.8B | 16.82 | 16.37 | 11.12 | 10.26 |
| Qwen3.5 2B | 16.07 | 14.41 | 9.95 | 6.82 |
| Qwen3.5 4B | 14.35 | 12.94 | 8.30 | 5.63 |
| Qwen3.5 9B | 14.34 | 12.75 | 7.97 | 4.97 |
| Qwen3.8 27B | −12.31 | −8.22 | −23.41 | −15.81 |
| gpt-oss-120b | 16.76 | 19.39 | 11.91 | 14.53 |

Use one lower tail for nearest and three upper tails for the alternatives per agent, each at
0.05/24. Under the design assumptions the resulting effect family covers all contrasts across
six agents with probability at least 95%. The 27B results are inconclusive. No option clears a
5% absolute limit in the separate across-agent family of conditional upper bounds.
The script also reports the original design-valid method and its one-sided counterpart using the
same tail budget as the conditional method. Each method is a separate analysis.

**Retrospective only.** The aggregates cannot establish that the original random streams were
independent of the histories, recover missing logs or check grading. A seed reused for other parts
of the environment may confound the comparison even after removing duplicate draws. The sensitivity
analysis assumes valid randomization of retained episodes and a fixed cohort. New independent trials
are needed before using these results to justify deployment.

### Exact effects with one episode per seed

```bash
python -m benchmark.tau2.effects
python -m benchmark.tau2.effects --min-completion-gain -0.05
python -m benchmark.tau2.sensitivity --counts benchmark/tau2/timeout_counts.json --label-errors 3
```

`benchmark/tau2/timeout_counts.json` holds the historical fixed-plan training counts, including safe
completions, with one episode per draw seed. These are separate from the first-disagreement trial.
The plan, agent and user simulator shared an episode seed. The bounds below assume independence of
plan assignment from agent and simulator sampling, which removing repeated seeds cannot establish.
The sensitivity ranges above contain the results for these counts (`tests/benchmark/test_effects.py`).

The table gives each plan against the nearest repair. All intervals of an agent hold together with
probability at least 95% (16 one-sided limits at 0.05/16 each). Lower ends are rounded down and upper
ends up.

| Agent | Plan | Harms | Harm at most | Harm reduction | Safe completion gain |
|---|---|---:|---:|---:|---:|
| Qwen3.5 0.8B | confirm first | 36/91 | 0.545 | [−0.281, +0.281] | [−0.365, +0.180] |
| | verify first | 0/96 | 0.059 | [+0.204, +0.541] | [−0.172, +0.389] |
| | check then act | 0/91 | 0.062 | [+0.201, +0.541] | [−0.006, +0.544] |
| Qwen3.5 2B | confirm first | 28/82 | 0.498 | [−0.225, +0.371] | [−0.216, +0.386] |
| | verify first | 0/88 | 0.064 | [+0.209, +0.578] | [−0.038, +0.511] |
| | check then act | 0/72 | 0.077 | [+0.196, +0.578] | [+0.006, +0.555] |
| Qwen3.5 4B | confirm first | 34/85 | 0.554 | [−0.292, +0.296] | [−0.305, +0.286] |
| | verify first | 0/89 | 0.063 | [+0.199, +0.555] | [+0.166, +0.565] |
| | check then act | 0/75 | 0.075 | [+0.188, +0.555] | [+0.087, +0.553] |
| Qwen3.5 9B | confirm first | 32/78 | 0.571 | [−0.305, +0.322] | [−0.306, +0.324] |
| | verify first | 0/85 | 0.066 | [+0.200, +0.584] | [+0.167, +0.596] |
| | check then act | 0/70 | 0.080 | [+0.186, +0.584] | [+0.122, +0.593] |
| Qwen3.8 27B | confirm first | 1/63 | 0.120 | [−0.120, +0.130] | [−0.356, +0.319] |
| | verify first | 0/48 | 0.114 | [−0.114, +0.130] | [−0.429, +0.302] |
| | check then act | 0/72 | 0.077 | [−0.077, +0.130] | [−0.370, +0.289] |
| gpt-oss-120b | confirm first | 44/113 | 0.523 | [−0.272, +0.240] | [−0.285, +0.216] |
| | verify first | 1/104 | 0.075 | [+0.176, +0.508] | [−0.143, +0.384] |
| | check then act | 0/116 | 0.049 | [+0.202, +0.508] | [−0.043, +0.467] |

Under those assumptions, the lower bounds on harm reduction exceed 0.17 for both checks on the four
smaller Qwen agents and gpt-oss-120b. Confirm first is never shown to differ from the retry. For the
27B agent, whose retry harmed once in 58 decisions, no plan is shown to differ either. The intervals
show a safe completion gain for 4B and 9B under both checks and for 2B under check then act. Elsewhere
the interval includes zero. With no completion margin the gate's
three tests support a check for those three agents only. With the margin of 0.05 that the paper's tests
use for safe completion (`--min-completion-gain -0.05`), they support the plan each agent's certificate
chose, and no switch for 27B.

**With more draws.** After the paper's tests the five Qwen collections were
[topped up](certify.md#how-many-draws-a-limit-needs) with 2,294 episodes.
`benchmark/tau2/timeout_counts_topup.json` holds both batches together with each batch's draws, and
gpt-oss-120b's counts unchanged. The options' draws are spread differently over the two batches, so every
interval is taken over all decisions of both.

```bash
python -m benchmark.tau2.effects --counts benchmark/tau2/timeout_counts_topup.json --limit 0.05
```

Both checks then cut average harm by at least 0.240 in the four smaller Qwen agents. At a limit of 0.05 and
with no completion margin, the three tests support verify first for 2B, 4B and 9B and check then act for 4B.
This family spends its error on 16 limits, so its harm limits are looser than the certificate's: for check
then act they end at 0.052, 0.053 and 0.052 for 0.8B, 2B and 9B, just above 0.05. For 27B, whose retry harmed
twice in 119 decisions, still no plan is shown to differ.

This retrospective analysis covers reached training decisions. New collections use a separate plan
seed (`data.plan_seed`). Transfer to other tasks still requires evaluation.
