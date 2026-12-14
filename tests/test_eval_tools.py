"""scripts/eval_tools.py 의 조회 기간 판정(next_holiday, covers_date)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_tools", Path(__file__).resolve().parent.parent / "scripts/eval_tools.py")
eval_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_tools)

ROW = {"next_holiday": "2026-12-25"}


def call(**args):
    return {"name": "get_holidays", "args": args}


def test_narrow_range_misses_next_holiday():
    assert eval_tools.covers(ROW, [call(**{"from": "2026-10-12", "to": "2026-10-31"})])


def test_range_with_next_holiday_passes():
    assert eval_tools.covers(ROW, [call(**{"from": "2026-10-12", "to": "2026-12-31"})]) == []


def test_empty_args_mean_one_year_like_the_tool():
    assert eval_tools.covers(ROW, [call()]) == []


def test_any_of_several_calls_can_cover():
    tools = [call(**{"from": "2027-01-01", "to": "2027-01-31"}), call(**{"from": "2027-02-01", "to": "2027-02-28"})]
    assert eval_tools.covers({"covers_date": "2027-02-08"}, tools) == []
    assert eval_tools.covers({"covers_date": "2027-02-08"}, tools[:1])


def test_rows_without_date_are_not_checked():
    assert eval_tools.covers({}, []) == []
