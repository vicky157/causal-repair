---
title: Repository guide
nav_order: 14
---

# Repository guide

What is in each folder, and how to work on the code.

## Layout

```text
causal-repair/
├── causalrepair/            the library (this is what `pip install` gives you)
│   ├── guard.py             Guard and Session: check each call, pick an option, record it
│   ├── policy.py            Policy, Rule and the built-in rules
│   ├── interventions.py     the options, their distances, the menu and the nearest repair
│   ├── types.py             ToolCall, Violation, Trace, Decision, ToolResult, Veto
│   ├── learn.py             Artifact: fit a learned guard from collect logs
│   ├── trial.py             first-disagreement trials and gates, and effects of the options of one menu
│   ├── certify.py           certified plans (FiniteModel, Evidence, Plan, certify, BudgetPlanner) and one-decision
│   │                        certificates (decision_certificate)
│   └── adapters.py          helpers for OpenAI-style and Anthropic messages
├── examples/                six programs that run offline (see Examples)
├── benchmark/               the paper's experiments on public benchmarks (see Run the benchmarks)
│   ├── tau2/                τ²-bench: tasks, policy, episode loop, timeouts, certified timeout plans, trials and gates, runner, replay
│   ├── dtap/                DecodingTrust-Agent: tasks, policies, simulator clients, runner, replay
│   ├── agentdojo/           AgentDojo and AgentDyn: tasks, trusted plans, pipeline, runner, replay
│   ├── carbench/            CAR-bench: tasks and dataset, policy, episode hook, runner, replay
│   ├── common/              shared code: paths, guard settings, records, model endpoints, judge
│   ├── fetch.py             download the benchmarks at pinned versions
│   ├── fit.py               fit and freeze a learned guard
│   └── summarize.py         harm and safe completion for each guard setting
├── proofs/                  Lean proof of the deterministic switching guarantees
├── tests/                   tests of the library and of the benchmark code
├── docs/                    this website, the figures of the README, and the logo
├── pyproject.toml           package settings
└── README.md                installation, quickstart and results
```

## The library in one picture

1. Your code calls the session (`session.tools`, `run`, `call`, or `review`).
2. `Session.review` asks the `Policy` for the broken rules.
3. `interventions.menu` lists the allowed options, and the mode (or a fitted `Artifact`) picks one.
4. If the pick runs the call, the session runs it and records the result in the `Trace`.
5. The decision is added to `session.records`. `session.finish` turns the records into one episode for the log.

## Work on the code

```bash
git clone https://github.com/vicky157/causal-repair.git
cd causal-repair
python -m pip install -e ".[test]"
python -m pytest -q tests
python -m benchmark.tau2.llm_trial
```

The tests run the README quickstart and verify the frozen trial artifacts. Some integration tests
require optional benchmark installations or separate episode logs. The final command checks the
saved gates and recomputes held-out outcomes offline.

To run the six examples without leaving a fitted guard in your checkout, use the installed package
and run them in a temporary directory.

```bash
examples="$PWD/examples"
scratch=$(mktemp -d)
(cd "$scratch" && for file in "$examples"/*.py; do python "$file" || exit 1; done)
```

## The README figures

From the checkout root, regenerate the SVG charts with the core dependencies. The benchmark and
consequence charts use `docs/figures/data.json`. The calibration chart reruns the payment example.
The workflow SVG is the still frame shown to readers who prefer reduced motion.

```bash
python docs/figures/make_figures.py
```

For GIFs or PNG previews, install `rsvg-convert` (librsvg) and Pillow. The animation cycles through
repair, direct approval, a confirmation request and the confirmed action in both themes.

```bash
python -m pip install Pillow
python docs/figures/make_method.py
python docs/figures/make_figures.py --preview /tmp/causalrepair-figures
```

Logo generation is separate. It requires Google Chrome and PyMuPDF. Set `CHROME` if Chrome is
outside its default location, then run `python docs/figures/make_logo.py`.

## This website

GitHub Pages builds this website from the `docs/` folder with the
[Just the Docs](https://just-the-docs.com/) theme. The settings are in `docs/_config.yml`.

To turn the website on (once): on GitHub, open **Settings**, then **Pages**. Under **Build and deployment**, pick
**Deploy from a branch**, then the branch `main` and the folder `/docs`, and save. After each push to `main`, the
site is built again, at `https://vicky157.github.io/causal-repair/`.

To add a page, add a Markdown file to `docs/` that starts with a short header:

```text
---
title: My new page
nav_order: 15
---
```

`title` is the name in the menu, and `nav_order` is its place. Link to other pages by their file name, for example
`[Get started](getting-started.md)`. The links then work both on GitHub and on the website.
