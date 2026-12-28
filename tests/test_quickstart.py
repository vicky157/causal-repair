"""Exercise the published README example with the real guard."""

import re
from pathlib import Path


def test_readme_refund_waits_for_confirmation(capsys):
    root = Path(__file__).resolve().parents[1]
    readme = root / "causalrepair/README.md"
    if not readme.is_file():
        readme = root / "README.md"

    text = readme.read_text(encoding="utf-8")
    quickstart = text.partition("\n## Quickstart\n")[2].partition("\n## ")[0]
    example = re.search(r"^```python\n(.*?)^```$", quickstart, re.MULTILINE | re.DOTALL)
    assert example, f"Missing Python example under Quickstart in {readme}"

    namespace = {}
    # The code is the checked-in example from this checkout, executed in a fresh namespace.
    exec(compile(example.group(1), f"{readme} (Quickstart)", "exec"), namespace)  # noqa: S102
    request, result = capsys.readouterr().out.splitlines()
    assert "explicit 'yes'" in request
    assert result == "Refunded 60 dollars on order 42"
    decisions = namespace["session"].trace.guard_decisions()
    assert [decision["executed"] for decision in decisions] == [False, True]
