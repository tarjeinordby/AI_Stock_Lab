"""A lost or damaged portfolio file must stop the run, never restart with fresh money."""

import json

import pytest

import modules.state as st


@pytest.fixture
def disk(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "STATE_DIR", str(tmp_path))
    for name in ("TRADES_FILE", "PERFORMANCE_FILE", "BENCHMARK_FILE"):
        monkeypatch.setattr(st, name, str(tmp_path / name.lower()))
    monkeypatch.delenv("ALLOW_NEW_PORTFOLIO", raising=False)
    return tmp_path


GOOD = {"cash": 9000.0, "positions": {"A": {"shares": 2.0, "avg_price": 50.0}}}


def test_missing_file_with_history_stops(disk):
    (disk / "performance_file").write_text("date,strategy\n2026-12-01,S\n")
    with pytest.raises(RuntimeError, match="mangler"):
        st.load_strategy_state("S")


def test_missing_file_can_be_restarted_on_purpose(disk, monkeypatch):
    (disk / "trades_file").write_text("date,strategy\n2026-12-01,S\n")
    monkeypatch.setenv("ALLOW_NEW_PORTFOLIO", "S")
    assert st.load_strategy_state("S")["cash"] == st.START_CAPITAL


def test_brand_new_strategy_starts_normally(disk):
    (disk / "performance_file").write_text("date,strategy\n2026-12-01,OTHER\n")
    assert st.load_strategy_state("S")["cash"] == st.START_CAPITAL


@pytest.mark.parametrize("bad", [
    {"positions": {}}, {"cash": 5.0}, {**GOOD, "cash": None}, {**GOOD, "cash": -50.0}, [],
    {**GOOD, "positions": {"A": {"shares": 2.0}}},
    {**GOOD, "positions": {"A": {"shares": 0, "avg_price": 50.0}}},
])
def test_incomplete_file_stops(disk, bad):
    (disk / "S.json").write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="ufullstendig"):
        st.load_strategy_state("S")


def test_complete_file_loads(disk):
    (disk / "S.json").write_text(json.dumps(GOOD))
    assert st.load_strategy_state("S")["cash"] == 9000.0


def test_damaged_benchmark_file_stops(disk):
    (disk / "benchmark_file").write_text("{ødelagt")
    with pytest.raises(RuntimeError):
        st.load_benchmark_state()


def test_interrupted_json_write_keeps_the_old_file(disk, monkeypatch):
    path = disk / "x.json"
    st.save_json({"a": 1}, str(path))

    def crash(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(st.json, "dump", crash)
    with pytest.raises(OSError):
        st.save_json({"a": 2}, str(path))
    assert json.loads(path.read_text()) == {"a": 1}
