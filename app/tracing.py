"""Langfuse 계측. 한 턴에서 어떤 단계가 무엇을 받고 무엇을 넘겼는지 기록한다.

- LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 둘 다 있을 때만 켠다. 없으면 아무것도 보내지 않고 앱은 그대로 돈다.
- 우리가 만든 관찰 단위만 보낸다(should_export_span=is_langfuse_span). Anthropic SDK 같은 라이브러리가
  스스로 만드는 OpenTelemetry 기록까지 보내면 같은 모델 호출이 두 번 잡혀 토큰과 비용 합계가 두 배가 된다.
- 입력과 출력 원문은 접근이 제한된 Langfuse 에만 보낸다. 보내기 전에 전화번호, 이메일, 카드 번호를 가린다.
  서버 로그(app/logs.py)에는 여전히 원문을 남기지 않는다.

근거 문서(Python SDK v5)
- https://langfuse.com/docs/observability/sdk/instrumentation
- https://langfuse.com/docs/observability/sdk/advanced-features
- https://langfuse.com/docs/observability/features/masking
"""
import contextvars
import os
import re
from contextlib import contextmanager
from datetime import datetime, timezone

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


class _Observation:
    """Langfuse 관찰 단위를 감싼다. 넘기는 값은 항상 가린 뒤 보낸다. 계측이 꺼져 있으면 아무것도 하지 않는다."""

    def __init__(self, inner=None):
        self.inner = inner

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
    with _client.start_as_current_observation(name=name, as_type=as_type, **fields) as inner:
        yield _Observation(inner)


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


def flush():
    """쌓인 기록을 바로 보낸다. Cloud Run은 응답 뒤에 CPU를 거의 주지 않으므로 응답을 닫기 전에 부른다."""
    if _client is None:
        return
    try:
        _client.flush()
    except Exception as error:
        log("WARNING", "Langfuse 전송 실패", error=type(error).__name__)
