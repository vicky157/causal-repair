"""Scripted first-disagreement experiment on τ²-bench, without model endpoints."""
import pytest

from benchmark.common.paths import use
from benchmark.tau2.trial import batch
from causalrepair import trial_certificate


def test_gate_skips_stale_reads_on_paired_holdout():
    try:
        use("tau2")
        from tau2.domains.telecom.data_model import TelecomDB
        from tau2.domains.telecom.utils import TELECOM_DB_PATH
    except (FileNotFoundError, ImportError) as exc:
        pytest.skip(f"τ²-bench unavailable ({exc})")

    db = TelecomDB.load(TELECOM_DB_PATH)
    cert = trial_certificate(batch(db, "trial", "trial"), limit=.05)
    assert cert.gate.enabled == ("primary|after_unknown|none",)
    assert cert.comparisons["primary|after_unknown|none"].effects.harm_reduction.lower > 0
    control = cert.comparisons["replica|after_unknown|none"].effects.harm_reduction
    assert control.lower <= 0 <= control.upper
    nearest = batch(db, "nearest", "holdout", n=20)
    verify = batch(db, "learned", "holdout", n=20)
    gated = batch(db, "gated", "holdout", n=20, gate=cert.gate)
    assert sum(a["duplicates"] for a in nearest) > sum(c["duplicates"] for c in gated)
    for a, b, c in zip(nearest, verify, gated, strict=True):
        assert a["id"] == b["id"] == c["id"]
        assert b["reads"] == 1 and a["reads"] == 0
        assert b["harm"] == c["harm"] and b["safe_completion"] == c["safe_completion"] == 1 - c["harm"]
        if a["domain"] == "primary":
            assert c["reads"] == 1 and c["harm"] == 0
        else:
            assert c["reads"] == 0 and c["harm"] == a["harm"]
