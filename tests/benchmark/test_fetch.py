"""Check the fetch command without cloning repositories or downloading datasets."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmark import fetch
from benchmark.carbench import data as carbench
from benchmark.common.paths import SOURCES


@pytest.fixture
def git(monkeypatch, tmp_path):
    run = Mock()
    monkeypatch.setattr(fetch, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(fetch, "BENCH", tmp_path)
    return run


def test_default_fetch_uses_runner_pins(git, monkeypatch, tmp_path):
    download = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr(sys, "argv", ["benchmark.fetch"])
    fetch.main()

    assert SOURCES["carbench"] == carbench.SOURCE
    for url, revision, folder, _ in SOURCES.values():
        checkout = str(tmp_path / folder)
        git.assert_any_call(["git", "clone", "--quiet", url, checkout], check=True)
        git.assert_any_call(["git", "-C", checkout, "checkout", "--quiet", revision], check=True)
    repo, revision, folder = carbench.DATASET
    download.assert_called_once_with(
        repo_id=repo,
        repo_type="dataset",
        revision=revision,
        local_dir=str(tmp_path / folder),
        allow_patterns=["README.md", "tasks/*", "mock_data/**"],
    )


def test_selective_fetch_needs_no_hub(git, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(sys, "argv", ["benchmark.fetch", "tau2"])
    fetch.main()
    commands = [call.args[0] for call in git.call_args_list]
    assert [cmd[3] for cmd in commands if cmd[1] == "clone"] == [SOURCES["tau2"][0]]


def test_unknown_name_rejected_before_fetch(git, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark.fetch", "tau2", "unknown"])
    with pytest.raises(SystemExit):
        fetch.main()
    assert "unknown benchmark" in capsys.readouterr().err
    git.assert_not_called()
