"""router 프롬프트 A/B 테스트: 그룹 나누기, 라벨 선택, 대체, 트레이스 기록."""
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import agent, router, tracing
from app.store.memory_store import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 10, 12, 14, tzinfo=timezone(timedelta(hours=9)))


class FakePrompt:
    is_fallback = False

    def __init__(self, label):
        self.label = label

    def compile(self, **variables):
        return f"{self.label} 지시문\n" + variables["tools"]


class FakeClient:
    """missing 에 든 라벨은 가져오지 못한다."""

    def __init__(self, missing=()):
        self.missing, self.labels = missing, []

    def get_prompt(self, name, label, **kwargs):
        self.labels.append(label)
        if label in self.missing:
            raise RuntimeError("프롬프트 없음")
        return FakePrompt(label)


class FakeLLM:
    model = "fake-json"
    can_reason = True
    system = None

    def complete_json(self, system, user):
        self.system = system
        return {"tools": [], "confidence": 0.9, "reason": "일상 대화"}


def user_in(group):
    return next(u for u in (f"user-{i}" for i in range(100)) if router.ab_group(u) == group)


@pytest.fixture
def ab_on(monkeypatch):
    monkeypatch.setenv("AB_TEST", "on")


@pytest.mark.parametrize("value", [None, "", "off", "true"])
def test_off_has_no_group(monkeypatch, value):
    monkeypatch.delenv("AB_TEST", raising=False)
    if value is not None:
        monkeypatch.setenv("AB_TEST", value)
    assert router.ab_group("user-1") is None


def test_same_user_keeps_group_after_restart(ab_on):
    """다른 프로세스에서도 같은 그룹이어야 한다. 파이썬 hash()였다면 여기서 걸린다."""
    users = [f"user-{i}" for i in range(20)]
    code = f"from app import router; print(''.join(router.ab_group(u) for u in {users!r}))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "".join(router.ab_group(u) for u in users)


def test_split_follows_threshold(monkeypatch, ab_on):
    def share_of_b():
        return sum(router.ab_group(f"user-{i}") == "b" for i in range(5000)) / 5000

    assert 0.47 < share_of_b() < 0.53
    monkeypatch.setattr(router, "AB_THRESHOLD", 90)
    assert 0.08 < share_of_b() < 0.12


@pytest.mark.parametrize("group,label", [("a", "prod-a"), ("b", "prod-b")])
def test_group_uses_its_label(monkeypatch, group, label):
    monkeypatch.setattr(tracing, "_client", FakeClient())
    llm = FakeLLM()
    choice = router.model_choose("안녕", [], NOW, "서울", llm, group=group)
    assert llm.system.startswith(f"{label} 지시문") and choice.prompt.label == choice.ab_label == label


def test_missing_label_falls_back_to_production_then_code(monkeypatch):
    client = FakeClient(missing=["prod-b"])
    monkeypatch.setattr(tracing, "_client", client)
    _, prompt, label = router.load_ab_prompt("b")
    assert client.labels == ["prod-b", "production"] and prompt.label == label == "production"

    monkeypatch.setattr(tracing, "_client", FakeClient(missing=["prod-b", "production"]))
    assert router.load_ab_prompt("b") == (router.router_prompt(), None, None)


def run_turn(monkeypatch, uid, message="안녕", served=None):
    """한 턴을 돌려 트레이스에 붙은 metadata 와 choose 가 받은 그룹을 돌려준다."""
    noted, groups = {}, []

    class Turn(tracing._Observation):
        def annotate(self, tags=None, metadata=None):
            noted.update(metadata or {})

    @contextmanager
    def fake_trace(*args, **kwargs):
        yield Turn()

    def fake_choose(message, history, now, location, llm, group=None, still_open=False):
        groups.append(group)
        return router.ToolChoice([], 0.9, "", "model", ab_label=served or router.AB_LABELS.get(group))

    from app.llm import FakeLLM as ChatLLM
    monkeypatch.setattr(tracing, "trace", fake_trace)
    monkeypatch.setattr(agent, "choose", fake_choose)
    list(agent.run_turn(message, uid, ChatLLM(), MemoryStore(), False))
    return noted, groups


def test_trace_records_variant(monkeypatch, ab_on):
    uid = user_in("b")
    noted, groups = run_turn(monkeypatch, uid)
    assert groups == ["b"] and noted["ab_variant"] == "b" and "ab_fallback" not in noted


def test_trace_marks_fallback(monkeypatch, ab_on):
    noted, _ = run_turn(monkeypatch, user_in("b"), served="production")
    assert noted["ab_variant"] == "b" and noted["ab_fallback"] is True


def test_off_leaves_trace_unchanged(monkeypatch):
    monkeypatch.delenv("AB_TEST", raising=False)
    noted, groups = run_turn(monkeypatch, "user-1")
    assert groups == [None] and not any(k.startswith("ab_") for k in noted)


def test_crisis_reply_is_outside_ab_test(monkeypatch, ab_on):
    noted, groups = run_turn(monkeypatch, user_in("a"), message="죽고 싶어")
    assert groups == [] and "ab_variant" not in noted
