"""부탁하지 않은 약속은 저장하지 않는다. 모델이 최근 대화의 지난 부탁을 다시 실행하는 것을 막는다."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import agent, router
from app.llm import FakeLLM
from app.store.memory_store import MemoryStore

NOW = datetime(2026, 10, 12, 14, tzinfo=timezone(timedelta(hours=9)))
ROWS = [json.loads(line) for line in
        (Path(__file__).resolve().parent.parent / "data/eval/tool_selection.jsonl").read_text(encoding="utf-8").splitlines()]


class EagerLLM(FakeLLM):
    """무슨 말을 해도 약속을 만들려고 하는 모델."""
    can_reason = True
    model = "eager"
    due_at = None

    def complete_json(self, system, user):
        due = self.due_at or (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        return {"tools": [{"name": "create_reminder", "args": {"text": "일찍 자기", "due_at": due}}],
                "confidence": 1.0, "reason": "약속"}


def talk(store, llm, *messages):
    for message in messages:
        list(agent.run_turn(message, "u1", llm, store, False))
    return len(store.list_reminders("u1", status="pending"))


@pytest.mark.parametrize("row", [r for r in ROWS if "create_reminder" in r["expected_tools"]], ids=lambda r: r["id"])
def test_every_eval_request_is_allowed(row):
    assert router.asks_reminder(row["message"], NOW)


@pytest.mark.parametrize("row", [r for r in ROWS if "create_reminder" not in r["expected_tools"]], ids=lambda r: r["id"])
def test_other_eval_messages_are_not_requests(row):
    assert not router.asks_reminder(row["message"], NOW)


@pytest.mark.parametrize("message", [
    "내일 8시에 알려줘", "약 먹는 거 까먹지 않게 해 줘", "내일 7시 알람 맞춰 줘", "내일 3시 병원 예약 등록해 줘",
    "저녁 9시에 말해 줄래?", "내일 아침에 깨워 줘", "비 오면 우산 챙기라고 알려 줘"])
def test_various_requests_are_allowed(message):
    assert router.asks_reminder(message, NOW)


@pytest.mark.parametrize("message", ["안녕, 뭐 해?", "12월에 연휴 있어?", "내일 날씨 알려 줘", "오늘 시험 잘 봤어", "고마워!"])
def test_past_request_is_not_repeated(message):
    assert talk(MemoryStore(), EagerLLM(), "내일 밤에 일찍 자라고 알려 줘", message) == 1


def test_second_request_is_still_saved():
    assert talk(MemoryStore(), EagerLLM(), "내일 밤에 일찍 자라고 알려 줘", "모레 8시에 약 먹으라고 알려 줘") == 2


def test_answer_to_failed_request_is_saved():
    """지난 시각이라 저장하지 못한 부탁은 다음 말로 이어받는다."""
    store, llm = MemoryStore(), EagerLLM()
    llm.due_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    assert talk(store, llm, "아침 8시에 약 먹으라고 알려 줘") == 0
    llm.due_at = None
    assert talk(store, llm, "그럼 내일로 해 줘") == 1


def test_answer_to_clarifying_question_is_saved():
    recent = [{"role": "user", "content": "약 먹으라고 알려 줘", "meta": {}},
              {"role": "assistant", "content": "몇 시에 알려 주면 돼?", "meta": {"tools": [], "action": "clarify"}}]
    still_open = router.reminder_open(recent, NOW)
    assert still_open and router.may_create_reminder("8시", NOW, still_open)
    assert not router.may_create_reminder("안녕, 뭐 해?", NOW, still_open)


@pytest.mark.parametrize("message", ["약 먹으라고 알려 줘", "퇴근할 때 우유 사라고 알려 줘"])
def test_request_without_time_asks_back(message):
    """시각을 말하지 않으면 모델이 지어낸 시각으로 저장하지 않는다. 이어서 시각을 말하면 저장한다."""
    choice = router.model_choose(message, [], NOW, "서울", EagerLLM())
    assert choice.tools == [] and choice.action == "clarify"
    assert "언제" in agent.system_prompt(agent.DEFAULT_CHARACTER, NOW, "서울", [], None, clarify=True, question=choice.question)
    store = MemoryStore()
    assert talk(store, EagerLLM(), message) == 0
    assert talk(store, EagerLLM(), "내일 아침 8시") == 1


@pytest.mark.parametrize("message", ["12월 25일에 선물 사라고 알려 줘", "주말에 청소하라고 알려 줘", "30분 뒤에 알려줘"])
def test_request_with_date_is_saved(message):
    assert [t["name"] for t in router.model_choose(message, [], NOW, "서울", EagerLLM()).tools] == ["create_reminder"]


@pytest.mark.parametrize("message,saved", [("아니 9시로 바꿔 줘", 2), ("내일 아침 8시", 2), ("오늘 시험 봤어", 1), ("오늘 뭐 해?", 1)])
def test_only_time_correction_reaches_the_tool(message, saved):
    assert talk(MemoryStore(), EagerLLM(), "내일 밤에 일찍 자라고 알려 줘", message) == saved


def test_yes_to_offer_is_saved():
    recent = [{"role": "user", "content": "내일 8시에 약 먹어야 해", "meta": {}},
              {"role": "assistant", "content": "그때 알려 줄까?", "meta": {"tools": []}}]
    assert router.may_create_reminder("응, 그렇게 해 줘", NOW, router.reminder_open(recent, NOW))
