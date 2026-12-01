import pandas as pd
import pytest

from gradeai.data.shifted import ShiftedSetLocked, load_shifted_test


def test_locked_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("GRADEAI_ALLOW_SHIFTED", raising=False)
    with pytest.raises(ShiftedSetLocked):
        load_shifted_test("test", path=tmp_path / "x.csv", log_path=tmp_path / "log.csv")


def test_unlocked_access_is_logged(monkeypatch, tmp_path):
    data = tmp_path / "shifted.csv"
    pd.DataFrame({"a": [1]}).to_csv(data, index=False)
    log = tmp_path / "log.csv"
    monkeypatch.setenv("GRADEAI_ALLOW_SHIFTED", "1")
    df = load_shifted_test("final eval", path=data, log_path=log)
    assert len(df) == 1
    assert "final eval" in log.read_text()
