"""Experiments of the paper on public agent benchmarks, built on the ``causalrepair`` library.

    benchmark/common     paths, guard settings ("arms"), model endpoints, episode records, the LLM-judge baseline
    benchmark/tau2       tau2-bench (airline, retail, telecom), including the ambiguous-timeout test
    benchmark/dtap       DecodingTrust-Agent (telecom, travel, finance, legal, customer service)
    benchmark/agentdojo  AgentDojo and AgentDyn
    benchmark/carbench   CAR-bench (in-car voice assistant)
    benchmark/fetch.py   fetch pinned benchmark sources and the CAR-bench dataset
    benchmark/fit.py     fit a learned guard from collection episodes
    benchmark/summarize.py  harm and safe completion per guard

See benchmark/README.md for setup and the exact commands behind each result.
"""
