"""AgentDojo and AgentDyn under the ``causalrepair`` guard.

    data.py      suites, tasks, the attack, and the collection/test split
    policy.py    the trusted planner (with the paper's plan cache) and the policy
    pipeline.py  the guard inside AgentDojo's agent pipeline, and a scripted agent for checks without a model
    attacks.py   the guard-aware attack
    run.py       run one arm on one benchmark (python -m benchmark.agentdojo.run --help)
    replay.py    check the guard's decisions against the paper's recorded runs
"""
