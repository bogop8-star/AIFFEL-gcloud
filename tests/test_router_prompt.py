"""도구 선택 지시문(router)을 Langfuse 프롬프트 관리에서 가져오기."""
from datetime import datetime, timedelta, timezone

from app import router, tracing


class FakePrompt:
    version = 2
    is_fallback = False

    def compile(self, **variables):
        return "LANGFUSE 지시문\n" + variables["tools"]


class FakeClient:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def get_prompt(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if self.fail:
            raise RuntimeError("연결 실패")
        return FakePrompt()


class FakeLLM:
    model = "fake-json"
    can_reason = True

    def __init__(self):
        self.system = None

    def complete_json(self, system, user):
        self.system = system
        return {"tools": [], "confidence": 0.9, "reason": "일상 대화"}


NOW = datetime(2026, 10, 12, 14, tzinfo=timezone(timedelta(hours=9)))


def test_template_keeps_code_text_with_tools_variable():
    assert "{{tools}}" in router.router_template()
    assert router.router_prompt() == router.router_template().replace("{{tools}}", router.tool_list())
    assert "{{" not in router.router_prompt()


def test_without_langfuse_uses_code_prompt():
    assert not tracing.enabled()
    text, prompt = router.load_router_prompt()
    assert text == router.router_prompt() and prompt is None


def test_label_follows_env(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    monkeypatch.setenv("ENV", "production")
    router.load_router_prompt()
    monkeypatch.setenv("ENV", "staging")
    router.load_router_prompt()
    assert [kwargs["label"] for _, kwargs in fake.calls] == ["production", "staging"]
    assert all(name == "router" and kwargs["fallback"] == router.router_template() for name, kwargs in fake.calls)


def test_langfuse_prompt_is_filled_and_linked(monkeypatch):
    monkeypatch.setattr(tracing, "_client", FakeClient())
    llm = FakeLLM()
    choice = router.model_choose("안녕", [], NOW, "서울", llm, label="staging")
    assert llm.system.startswith("LANGFUSE 지시문") and "get_weather" in llm.system
    assert choice.prompt.version == 2


def test_fetch_failure_falls_back_to_code_prompt(monkeypatch):
    monkeypatch.setattr(tracing, "_client", FakeClient(fail=True))
    llm = FakeLLM()
    choice = router.model_choose("안녕", [], NOW, "서울", llm)
    assert llm.system == router.router_prompt() and choice.prompt is None


class ReminderLLM(FakeLLM):
    def __init__(self, due_at):
        super().__init__()
        self.due_at = due_at

    def complete_json(self, system, user):
        return {"tools": [{"name": "create_reminder", "args": {"text": "일찍 자기", "due_at": self.due_at}}],
                "confidence": 1.0, "reason": "약속"}


def test_day_before_is_computed_by_code():
    choice = router.model_choose("금요일 시험 전날 밤에 일찍 자라고 알려 줘", [], NOW, "서울",
                                 ReminderLLM("2026-10-14T21:00:00+09:00"))
    assert choice.tools[0]["args"]["due_at"] == "2026-10-15T21:00:00+09:00"
    assert any("2026-10-15" in g for g in choice.guards)


def test_right_day_before_is_kept():
    choice = router.model_choose("금요일 시험 전날 밤에 일찍 자라고 알려 줘", [], NOW, "서울",
                                 ReminderLLM("2026-10-15T21:00:00+09:00"))
    assert choice.tools[0]["args"]["due_at"] == "2026-10-15T21:00:00+09:00" and not choice.guards
