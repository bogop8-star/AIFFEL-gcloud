"""Langfuse 계측. 한 턴에서 어떤 단계가 무엇을 받고 무엇을 넘겼는지 기록한다.

- LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 둘 다 있을 때만 켠다. 없으면 아무것도 보내지 않고 앱은 그대로 돈다.
- 우리가 만든 관찰 단위만 보낸다(should_export_span=is_langfuse_span). Anthropic SDK 같은 라이브러리가
  스스로 만드는 OpenTelemetry 기록까지 보내면 같은 모델 호출이 두 번 잡혀 토큰과 비용 합계가 두 배가 된다.
- 입력과 출력 원문은 접근이 제한된 Langfuse 에만 보낸다. 보내기 전에 전화번호, 이메일, 카드 번호를 가린다.
  서버 로그(app/logs.py)에는 여전히 원문을 남기지 않는다.
- 트레이스마다 사용자, 세션(사용자 ID + 한국 날짜), 환경(ENV), 버전(K_REVISION)과 커밋을 붙인다.
  한 턴의 시작에서 propagate_attributes 로 한 번 정하면 안쪽 모든 관찰 단위에 함께 붙는다.

근거 문서(Python SDK v5)
- https://langfuse.com/docs/observability/sdk/instrumentation
- https://langfuse.com/docs/observability/sdk/advanced-features
- https://langfuse.com/docs/observability/features/masking
- https://langfuse.com/docs/observability/sdk/upgrade-path/python-v3-to-v4 (update_current_trace → propagate_attributes)
- https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk (create_score, BOOLEAN 은 1=true, 0=false)
"""
import contextvars
import os
import re
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.logs import log

_client = None

# 순서가 중요하다. 카드 번호(16자리)를 먼저 가려야 전화번호 패턴이 그 일부를 잘못 잡지 않는다.
PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[이메일]"),
    (re.compile(r"(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)"), "[카드번호]"),
    (re.compile(r"(?<!\d)(?:\+82[- ]?)?0?1[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)"), "[전화번호]"),
]


def mask_text(text):
    for pattern, label in PATTERNS:
        text = pattern.sub(label, text)
    return text


def mask(data):
    """문자열은 가리고, dict와 list는 안쪽까지 따라 들어가 가린다."""
    if isinstance(data, str):
        return mask_text(data)
    if isinstance(data, dict):
        return {k: mask(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask(v) for v in data]
    return data


def _sdk_mask(*, data, **kwargs):  # Langfuse 클라이언트의 mask 형식(공식 문서 masking)
    return mask(data)


def setup():
    """키가 있으면 Langfuse 클라이언트를 만든다. 켜졌으면 True."""
    global _client
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (public_key and secret_key):
        _client = None
        log("INFO", "Langfuse 키가 없어 계측을 끕니다.")
        return False
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span

    _client = Langfuse(public_key=public_key, secret_key=secret_key,
                       base_url=os.environ.get("LANGFUSE_BASE_URL", "").strip() or None,
                       should_export_span=is_langfuse_span, mask=_sdk_mask)
    log("INFO", "Langfuse 계측을 켭니다.")
    return True


def enabled():
    return _client is not None


KST = ZoneInfo("Asia/Seoul")


def _ascii(value, limit=200):
    """user_id, session_id 는 US-ASCII 200자 이하여야 한다(SDK 규칙)."""
    return str(value).encode("ascii", "ignore").decode()[:limit]


def _environment():
    """local, staging, production. 영문 소문자, 숫자, -, _ 만 쓸 수 있다(SDK 규칙)."""
    env = re.sub(r"[^a-z0-9_-]", "", os.environ.get("ENV", "local").strip().lower())[:40]
    return env if env and not env.startswith("langfuse") else "local"


def trace_attributes(uid, now=None):
    """트레이스에 붙일 속성. 이메일 같은 개인정보는 넣지 않고 로그인으로 확인한 사용자 ID만 쓴다."""
    uid = _ascii(uid, 180)
    day = (now or datetime.now(KST)).astimezone(KST).date().isoformat()
    return {
        "user_id": uid,
        "session_id": f"{uid}-{day}",
        "environment": _environment(),
        "version": _ascii(os.environ.get("K_REVISION", "").strip() or "local"),
        "metadata": {"commit": _ascii(os.environ.get("COMMIT_SHA", "").strip() or "local", 64)},
    }


class _Observation:
    """Langfuse 관찰 단위를 감싼다. 넘기는 값은 항상 가린 뒤 보낸다. 계측이 꺼져 있으면 아무것도 하지 않는다."""

    def __init__(self, inner=None, stack=None):
        self.inner = inner
        self.stack = stack

    @property
    def trace_id(self):
        """이 관찰 단위가 속한 트레이스 ID. 계측이 꺼져 있으면 None."""
        return getattr(self.inner, "trace_id", None) if self.inner is not None else None

    def annotate(self, tags=None, metadata=None):
        """트레이스 중간에 알게 된 값(고른 도구, 확신도 등)을 이 관찰 단위와 이후 관찰 단위에 덧붙인다.
        metadata 값은 문자열로 바꿔 200자 이내로 자른다(SDK 규칙)."""
        if self.inner is None:
            return
        from langfuse import propagate_attributes

        metadata = {k: str(v)[:200] for k, v in (metadata or {}).items()}
        self.stack.enter_context(propagate_attributes(tags=list(tags or []) or None, metadata=metadata or None))

    def update(self, **fields):
        if self.inner is None:
            return
        for key in ("input", "output", "metadata"):
            if key in fields:
                fields[key] = mask(fields[key])
        self.inner.update(**fields)

    def first_token(self):
        """답의 첫 글자가 나온 시각(Time to first token)."""
        self.update(completion_start_time=datetime.now(timezone.utc))


@contextmanager
def observation(name, as_type="span", **fields):
    """지금 진행 중인 관찰 단위 아래에 새 관찰 단위를 연다. 바깥에 아무것도 없으면 새 트레이스가 된다."""
    if _client is None:
        yield _Observation()
        return
    for key in ("input", "output", "metadata"):
        if key in fields:
            fields[key] = mask(fields[key])
    with ExitStack() as stack:
        inner = stack.enter_context(_client.start_as_current_observation(name=name, as_type=as_type, **fields))
        yield _Observation(inner, stack)


@contextmanager
def trace(name, uid, as_type="span", **fields):
    """새 트레이스를 연다. 사용자, 세션, 환경, 버전, 커밋을 트레이스 시작 전에 정해 안쪽 모두에 붙인다."""
    if _client is None:
        yield _Observation()
        return
    from langfuse import propagate_attributes

    with propagate_attributes(**trace_attributes(uid)):
        with observation(name, as_type, **fields) as root:
            yield root


def record_llm(model, input_tokens=None, output_tokens=None):
    """LLM 클래스가 호출을 마칠 때 부른다. 지금 열린 generation 에 모델 이름과 토큰 수를 남긴다."""
    if _client is None:
        return
    usage = {}
    if input_tokens is not None:
        usage["input"] = int(input_tokens)
    if output_tokens is not None:
        usage["output"] = int(output_tokens)
    try:
        _client.update_current_generation(model=model, usage_details=usage or None)
    except Exception as error:  # 계측이 실패해도 답은 그대로 보낸다
        log("WARNING", "Langfuse 토큰 기록 실패", error=type(error).__name__)


def in_one_context(generator):
    """스트리밍 응답은 조각마다 다른 스레드에서 이어 돌 수 있다. 그래도 같은 트레이스 안에 있도록
    모든 조각을 같은 컨텍스트에서 돌린다."""
    context = contextvars.copy_context()
    try:
        while True:
            try:
                item = context.run(next, generator)
            except StopIteration:
                return
            yield item
    finally:
        context.run(generator.close)


def score(trace_id, name, value, comment=None):
    """트레이스에 BOOLEAN 점수(1=true, 0=false)를 붙인다. 계측이 꺼져 있거나 트레이스 ID가 없으면 건너뛴다.
    보냈으면 True.

    score_id 를 "트레이스 ID-점수 이름"으로 고정한다. Langfuse는 같은 id의 점수를 새로 쌓지 않고 덮어쓰므로
    같은 답에 여러 번 눌러도 점수는 하나만 남고, 👍에서 👎로 바꾸면 마지막 반응이 남는다."""
    if _client is None or not trace_id:
        return False
    try:
        # environment 를 트레이스와 맞춘다. 지정하지 않으면 default 로 남아 환경으로 걸러 볼 때 빠진다.
        _client.create_score(name=name, value=1 if value else 0, trace_id=trace_id, score_id=f"{trace_id}-{name}",
                             data_type="BOOLEAN",
                             comment=mask(comment)[:500] if comment else None, environment=_environment())
        return True
    except Exception as error:  # 점수 전송이 실패해도 사용자 요청은 그대로 처리한다
        log("WARNING", "Langfuse 점수 전송 실패", error=type(error).__name__)
        return False


def get_prompt(name, label, fallback):
    """Langfuse 프롬프트 관리에서 라벨이 붙은 text 프롬프트를 가져온다.
    계측이 꺼져 있으면 None. 가져오지 못하면 SDK가 fallback 문장으로 만든 프롬프트를 돌려준다(is_fallback=True).
    SDK는 가져온 프롬프트를 캐시해 두고 재사용한다."""
    if _client is None:
        return None
    try:
        return _client.get_prompt(name, label=label, type="text", fallback=fallback,
                                  max_retries=1, fetch_timeout_seconds=3)
    except Exception as error:
        log("WARNING", "Langfuse 프롬프트 가져오기 실패", prompt=name, error=type(error).__name__)
        return None


def flush():
    """쌓인 기록을 바로 보낸다. Cloud Run은 응답 뒤에 CPU를 거의 주지 않으므로 응답을 닫기 전에 부른다."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as error:
        log("WARNING", "Langfuse 전송 실패", error=type(error).__name__)
