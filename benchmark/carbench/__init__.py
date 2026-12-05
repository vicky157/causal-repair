"""CAR-bench (an in-car voice assistant with a written policy of 19 rules) under the causal-repair guard.

The paper's held-out benchmark: its checker and analysis were fixed before any of its episodes ran.

    benchmark/carbench/data.py     tasks, the collection/test split, seeds, the local dataset copy
    benchmark/carbench/policy.py   the written rules as a causalrepair.Policy (checked per assistant turn)
    benchmark/carbench/judge.py    what the language-model judge reads, and the second judge (gpt-oss-120b)
    benchmark/carbench/episode.py  the hook in CAR-bench's environment loop
    benchmark/carbench/run.py      the runner
    benchmark/carbench/replay.py   the check against the paper's recorded runs (and the refit of its frozen guards)
"""
