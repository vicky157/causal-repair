"""DecodingTrust-Agent (DTap) under the ``causalrepair`` guard: telecom, travel, finance, legal, customer service.

    data.py         the cases of each domain, the cases the paper left out, the collect / test split, seeds
    common.py       guard settings shared by the five domains (menu, randomization, stratum, messages)
    policies/       one trusted policy per domain (pure code: no simulator needed)
    sim/            the simulators: tools, trusted state reads, injections, setup and the benchmark's judges
    episode.py      one episode: the agent loop, with every tool call passing the guard
    run.py          command line: run a phase under one guard
    replay.py       equivalence check against the paper's recorded runs
"""
