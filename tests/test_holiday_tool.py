"""공휴일 도구: 주말과 이어진 연휴, 기간 밖 다음 공휴일. 네트워크 없이 공휴일 목록을 바꿔 끼운다."""
from datetime import date
from types import SimpleNamespace

from app import tools

HOLIDAYS = {
    2026: [(date(2026, 10, 5), "개천절"), (date(2026, 10, 9), "한글날"), (date(2026, 12, 25), "크리스마스")],
    2027: [(date(2027, 1, 1), "새해"), (date(2027, 2, 9), "설날"), (date(2027, 2, 6), "설날"), (date(2027, 2, 8), "설날")],
    2028: [],
}
CTX = SimpleNamespace(timezone="Asia/Seoul")


def run(monkeypatch, args):
    monkeypatch.setattr(tools, "holidays_of", lambda year: HOLIDAYS.get(year, []))
    return tools.get_holidays(args, CTX)


def test_friday_holiday_becomes_three_day_weekend(monkeypatch):
    result = run(monkeypatch, {"from": "2026-12-01", "to": "2026-12-31"})
    assert "12월 25일(금)~27일(일), 사흘 연휴" in result.summary
    assert result.data["long_weekends"] == [{"from": "2026-12-25", "to": "2026-12-27", "days": 3}]


def test_seollal_joins_weekend_in_date_order(monkeypatch):
    result = run(monkeypatch, {"from": "2027-02-01", "to": "2027-02-28"})
    assert "2월 6일(토) 설날, 2월 8일(월) 설날, 2월 9일(화) 설날" in result.summary
    assert "2월 6일(토)~9일(화), 나흘 연휴" in result.summary


def test_empty_range_tells_next_holiday_with_year(monkeypatch):
    result = run(monkeypatch, {"from": "2026-12-26", "to": "2026-12-31"})
    assert "공휴일이 없습니다" in result.summary
    assert "이 기간 뒤 첫 공휴일은 2027년 1월 1일(금) 새해" in result.summary
    assert result.data["next_holiday"] == {"date": "2027-01-01", "name": "새해"}


def test_midweek_holiday_is_not_long_weekend(monkeypatch):
    HOLIDAYS[2026].append((date(2026, 11, 18), "테스트(수)"))
    try:
        result = run(monkeypatch, {"from": "2026-11-01", "to": "2026-11-30"})
    finally:
        HOLIDAYS[2026].pop()
    assert "사흘 이상 쉬는 연휴는 없습니다" in result.summary
