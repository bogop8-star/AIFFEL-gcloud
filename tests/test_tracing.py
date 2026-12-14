"""Langfuse 계측 테스트. 실제 Langfuse 로는 아무것도 보내지 않는다."""
import json
from contextlib import contextmanager

from fastapi.testclient import TestClient

from app import tracing
from app.main import app, store


def test_tracing_is_off_without_keys_and_chat_still_works():
    assert not tracing.enabled()
    r = TestClient(app).post("/api/chat", json={"message": "오늘 서울 날씨 어때?"})
    assert r.status_code == 200
    assert '"type": "done"' in r.text


def test_mask_hides_phone_email_and_card():
    text = "내 번호 010-1234-5678, 메일 friend@example.com, 카드 1234-5678-9012-3456 이야"
    masked = tracing.mask_text(text)
    assert "010-1234-5678" not in masked and "[전화번호]" in masked
    assert "friend@example.com" not in masked and "[이메일]" in masked
    assert "1234-5678-9012-3456" not in masked and "[카드번호]" in masked
    assert tracing.mask({"a": ["01012345678"]}) == {"a": ["[전화번호]"]}


class FakeObservation:
    trace_id = "trace-fake-1"

    def __init__(self, record):
        self.record = record

    def update(self, **fields):
        self.record.setdefault("updates", []).append(fields)


class FakeClient:
    """Langfuse 클라이언트 대신 무엇을 보내려 했는지만 모은다."""

    def __init__(self):
        self.observations = []
        self.generations = []
        self.flushed = 0
        self.scores = []

    @contextmanager
    def start_as_current_observation(self, **fields):
        record = dict(fields)
        self.observations.append(record)
        yield FakeObservation(record)

    def update_current_generation(self, **fields):
        self.generations.append(fields)

    def create_score(self, **fields):
        self.scores.append(fields)

    def flush(self):
        self.flushed += 1


def test_turn_records_planned_observations_with_masked_input(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    r = TestClient(app).post("/api/chat", json={"message": "도쿄 날씨 어때? 연락처는 010-1234-5678"})
    assert r.status_code == 200

    names = [o["name"] for o in fake.observations]
    assert names == ["chat-turn", "safety", "choose-tools", "tool:get_weather", "reply", "memory-update"]
    kinds = {o["name"]: o.get("as_type") for o in fake.observations}
    assert kinds["choose-tools"] == kinds["reply"] == kinds["memory-update"] == "generation"
    assert kinds["safety"] == kinds["tool:get_weather"] == "span"
    assert all(o["model"] == "fake" for o in fake.observations if o.get("as_type") == "generation")

    turn = fake.observations[0]
    assert "010-1234-5678" not in str(turn) and "[전화번호]" in str(turn["input"])
    tool = fake.observations[3]
    assert tool["updates"][0]["output"]["ok"] in (True, False)  # 성공 여부가 남는다
    choose = fake.observations[2]["updates"][0]["output"]
    assert choose["decided_by"] == "rule" and "confidence" in choose
    reply = fake.observations[4]["updates"]
    assert "completion_start_time" in reply[0]
    assert fake.flushed == 1


def test_trace_attributes_use_user_id_korean_date_env_and_revision(monkeypatch):
    from datetime import datetime, timezone

    monkeypatch.setenv("ENV", "staging")
    monkeypatch.setenv("K_REVISION", "friend-agent-staging-00052-abc")
    monkeypatch.setenv("COMMIT_SHA", "abc123")
    # UTC 12월 11일 16시 = 한국 12월 12일 새벽 1시 → 세션 날짜는 한국 기준
    attrs = tracing.trace_attributes("user-1", datetime(2026, 12, 11, 16, 0, tzinfo=timezone.utc))
    assert attrs == {"user_id": "user-1", "session_id": "user-1-2026-12-12", "environment": "staging",
                     "version": "friend-agent-staging-00052-abc", "metadata": {"commit": "abc123"}}


def test_version_is_local_without_revision(monkeypatch):
    monkeypatch.delenv("K_REVISION", raising=False)
    monkeypatch.setenv("ENV", "local")
    attrs = tracing.trace_attributes("user-1")
    assert attrs["version"] == "local" and attrs["environment"] == "local"


def last_reply_id(client):
    r = client.post("/api/chat", json={"message": "그냥 심심해"})
    return [json.loads(line) for line in r.text.splitlines() if '"done"' in line][-1]["message_id"]


def test_feedback_and_report_become_scores_on_the_reply_trace(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    client = TestClient(app)
    message_id = last_reply_id(client)

    assert client.post("/api/feedback", json={"message_id": message_id, "liked": False}).status_code == 200
    assert client.post("/api/report", json={"message_id": message_id, "reason": "연락처 010-1234-5678 이 보여요"}).status_code == 200
    feedback, report = fake.scores
    assert feedback == {"name": "user-feedback", "value": 0, "trace_id": "trace-fake-1",
                        "score_id": "trace-fake-1-user-feedback", "data_type": "BOOLEAN",
                        "comment": None, "environment": "test"}
    assert report["name"] == "report" and report["value"] == 1 and report["data_type"] == "BOOLEAN"
    assert "010-1234-5678" not in report["comment"] and "[전화번호]" in report["comment"]
    assert fake.flushed >= 3  # 대화 1번 + 반응 2번


def test_same_reply_feedback_keeps_one_score_id(monkeypatch):
    # 같은 답에 여러 번 눌러도 score_id 가 같아 Langfuse에서 하나로 덮어써진다.
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    client = TestClient(app)
    message_id = last_reply_id(client)
    for liked in (True, True, False):
        client.post("/api/feedback", json={"message_id": message_id, "liked": liked})
    assert {s["score_id"] for s in fake.scores} == {"trace-fake-1-user-feedback"}
    assert fake.scores[-1]["value"] == 0


def test_cannot_score_someone_elses_message(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    other = store.add_message("someone-else", "assistant", "남의 답", {"trace_id": "trace-of-other"})
    client = TestClient(app)
    assert client.post("/api/feedback", json={"message_id": other["id"], "liked": True}).status_code == 404
    assert client.post("/api/report", json={"message_id": other["id"], "reason": ""}).status_code == 404
    assert fake.scores == []


def test_feedback_works_without_langfuse_keys():
    assert not tracing.enabled()
    client = TestClient(app)
    message_id = last_reply_id(client)
    assert client.post("/api/feedback", json={"message_id": message_id, "liked": True}).json() == {"ok": True}
