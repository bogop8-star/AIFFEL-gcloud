"""메시지마다 쓸 도구를 고르는 도구 선택기.

1. 모델이 메시지와 최근 대화를 읽고 도구를 0~2개 고른다. 확신도(0~1)와 이유를 함께 낸다.
2. 안전장치: 확신도가 기준보다 낮으면 도구를 쓰지 않고 되묻는다(코드 규칙).
fake 모드처럼 모델을 쓰지 않을 때나 모델 응답을 읽지 못했을 때는 키워드 규칙이 같은 형식으로 답한다.

도구 선택 지시문은 Langfuse 프롬프트 관리의 "router" 프롬프트에서 가져온다(ENV=production 이면 production 라벨,
그 밖에는 staging 라벨). 도구 목록은 {{tools}} 변수로 채운다. 가져오지 못하면 아래 router_template() 의 문장을 쓴다.

A/B 테스트: 환경변수 AB_TEST=on 이면 사용자 ID로 그룹을 정해 prod-a 또는 prod-b 라벨의 지시문을 쓴다.
그 라벨을 쓰지 못하면 production 라벨, 그것도 안 되면 코드 속 문장으로 답한다. off 거나 없으면 위와 같다.
근거 문서: https://langfuse.com/docs/prompt-management/features/a-b-testing
"""
import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from app import tracing, when
from app.logs import log
from app.tools import CITIES, TOOLS

CONFIDENCE_THRESHOLD = 0.6
MAX_TOOLS = 2

KEYWORDS = {
    "get_weather": ["날씨", "비 와", "비와", "비 올", "비올", "우산", "더워", "추워", "덥", "춥", "기온", "눈 와", "눈 올", "뭐 입", "쌀쌀", "따뜻"],
    "get_air_quality": ["미세먼지", "초미세", "공기", "마스크", "환기", "황사"],
    "get_holidays": ["공휴일", "휴일", "연휴", "빨간 날", "빨간날", "쉬는 날"],
}
# "토요일 날씨 알려 줘"는 약속이 아니다. 약속은 "~라고 알려 줘", "잊지 않게", "리마인드"처럼 부탁하는 말이 있어야 한다.
ASK_PATTERN = re.compile(r"(라고|으라고|하라고)\s*(꼭\s*)?(알려|말해)|잊지 않게|리마인드|깨워")
# 모델이 고른 약속 저장을 허락할 때 보는 말. 키워드 규칙(ASK_PATTERN)보다 넓게 받는다.
REMIND_PATTERN = re.compile(
    r"(잊지|까먹지)\s*(않|말|마)|(잊으면|까먹으면)\s*안|챙겨\s*(줘|주)"
    r"|(알람|알림)\s*(을|좀|하나)?\s*(맞춰|설정|걸어|등록|추가|해\s*줘|부탁)|(등록|저장|추가|예약|설정)해\s*(줘|주|줄)")
TELL_PATTERN = re.compile(r"(알려|말해|얘기해|이야기해)\s*(줘|주|줄|달)")
OFFER_PATTERN = re.compile(r"(알려|말해|얘기해|깨워|챙겨)\s*(줄까|드릴까)|(알림|알람|약속).{0,12}(할까|줄까|둘까|맞출까)")
# 시각만 말한 메시지. 방금 한 부탁의 시각을 답하거나 고치는 말이다("내일 아침 8시", "아니 9시로 바꿔 줘").
TIME_ONLY_PATTERN = re.compile(
    r"(아니|음|그럼|그러면|그냥|[\s,.!~]|오늘|내일|모레|글피|(이번|다음)\s*주|[월화수목금토일]요일|새벽|아침|오전|점심|오후|저녁|밤"
    r"|\d+\s*(시간|시|분|일|월)|반|뒤|후|에|으?로|쯤|정도|말고|(해|바꿔|옮겨|미뤄|당겨)\s*줘|부탁해)+")
DATE_PATTERN = re.compile(r"\d+\s*(월|일|주)|주말|정오|자정|(이번|다음)\s*(주|달)")
CANCEL_WORDS = ["취소", "지워", "없던 걸로", "안 알려 줘도", "안 알려줘도"]
LIST_PATTERN = re.compile(r"(약속|알림|리마인드).*(뭐|목록|있어|있지|있었|보여|확인)")


PROMPT_NAME = "router"


def tool_list():
    """지시문의 {{tools}} 자리에 들어갈 도구 목록. 코드의 TOOLS 에서 만든다."""
    return "\n".join(f"- {name}: {t['desc']}. 인자 {t['args']}" for name, t in TOOLS.items())


def router_prompt():
    """도구 목록을 채운 코드 속 지시문. Langfuse 에서 가져오지 못할 때 이 문장으로 답한다."""
    return router_template().replace("{{tools}}", tool_list())


def prompt_label():
    """운영은 production, 그 밖(staging, local)은 staging 라벨의 지시문을 쓴다."""
    return "production" if os.environ.get("ENV", "local").strip() == "production" else "staging"


AB_LABELS = {"a": "prod-a", "b": "prod-b"}
AB_THRESHOLD = 50   # 0~99 중 이 값보다 작으면 A. B를 10%로 시작하려면 90


def ab_group(uid):
    """AB_TEST=on 일 때 이 사용자의 그룹("a" 또는 "b"). 꺼져 있거나 사용자 ID가 없으면 None.
    파이썬 hash()는 프로세스마다 값이 달라 재시작하면 그룹이 섞인다. 늘 같은 값이 나오는 SHA-256을 쓴다."""
    if os.environ.get("AB_TEST", "off").strip().lower() != "on" or not uid:
        return None
    number = int(hashlib.sha256(f"{PROMPT_NAME}:{uid}".encode()).hexdigest(), 16) % 100
    return "a" if number < AB_THRESHOLD else "b"


def load_ab_prompt(group):
    """(채운 지시문, Langfuse 프롬프트, 실제로 쓴 라벨). 그룹 라벨 → production 라벨 → 코드 속 문장 순서로 시도한다."""
    for label in (AB_LABELS[group], "production"):
        prompt = tracing.get_prompt(PROMPT_NAME, label, None)   # fallback 이 없으면 실패할 때 None
        if prompt is None:
            continue
        try:
            return prompt.compile(tools=tool_list()), prompt, label
        except Exception as error:
            log("WARNING", "router 프롬프트 채우기 실패", label=label, error=type(error).__name__)
    return router_prompt(), None, None


def load_router_prompt(label=None):
    """(채운 지시문, Langfuse 프롬프트 또는 None). 가져오지 못하면 코드 속 문장과 None."""
    prompt = tracing.get_prompt(PROMPT_NAME, label or prompt_label(), router_template())
    if prompt is None:
        return router_prompt(), None
    try:
        return prompt.compile(tools=tool_list()), prompt
    except Exception as error:  # 변수가 맞지 않는 버전이면 코드 속 문장으로 답한다
        log("WARNING", "router 프롬프트 채우기 실패, 코드 속 지시문을 씀", error=type(error).__name__)
        return router_prompt(), None


def router_template():
    """Langfuse router 프롬프트 버전 1과 같은 문장. 도구 목록은 {{tools}} 변수로 둔다."""
    tools = "{{tools}}"
    return "\n".join([
        "너는 AI 친구 서비스에서 사용자 메시지에 답하기 전에 필요한 도구를 고르는 선택기다.",
        "쓸 수 있는 도구:",
        tools,
        "",
        "규칙:",
        "- 도구가 필요 없는 일상 대화면 tools 를 빈 배열로 둔다. 대부분의 메시지는 여기에 해당한다.",
        f"- 꼭 필요한 도구만 최대 {MAX_TOOLS}개 고른다. 묻지 않은 정보의 도구는 덧붙이지 않는다(날씨만 물으면 get_weather 하나).",
        "- 날씨나 미세먼지 이야기를 해도 예보를 묻는 게 아니라 경험이나 하소연이면 도구를 쓰지 않는다.",
        "- location 은 메시지에 도시 이름이 있으면 그 도시, 없으면 사용자 지역이다.",
        "- date 는 [달력]을 보고 정한 YYYY-MM-DD 날짜다. 날짜 표현이 없으면 오늘이다.",
        "- create_reminder 는 사용자가 나중에 알려 달라고 분명히 부탁할 때만 고른다. 일정이 있다는 이야기만 하면 고르지 않는다.",
        "- create_reminder 의 text 는 알려 줄 내용만 짧게 쓴다. 예: '우산 챙기기', '일찍 자기'.",
        "- create_reminder 의 due_at 은 [지금] 시각과 시간대를 기준으로 계산한다. 시각 없이 날짜만 있으면 09:00, 아침 08:00, 점심 12:00, 저녁 19:00, 밤 21:00 으로 한다.",
        "- 최근 대화를 보고 '그럼 모레는?' 같은 이어지는 질문의 도구와 인자를 정한다.",
        "- confidence 는 고른 결과가 맞을 확신을 0과 1 사이 숫자로 쓴다.",
        "- reason 은 고른 이유를 한국어 한 문장으로 쓴다.",
        '- 반드시 JSON 하나로만 답한다: {"tools": [{"name": "도구 이름", "args": {인자}}], "confidence": 0과 1 사이 숫자, "reason": "이유"}',
    ])


@dataclass
class ToolChoice:
    tools: list                          # [{"name": ..., "args": {...}}]
    confidence: float
    reason: str
    decided_by: str                      # model, rule
    action: str = "answer"               # answer, clarify
    question: str = ""                   # clarify 일 때 꼭 물을 것. 비어 있으면 무엇을 원하는지 되묻는다
    guards: list = field(default_factory=list)
    prompt: object = None                # 쓴 Langfuse 프롬프트(트레이스 연결용). 코드 속 문장이면 None
    ab_label: str | None = None          # A/B 테스트에서 실제로 쓴 라벨. 그룹 라벨과 다르면 대체된 답이다


# ── 키워드 규칙 ─────────────────────────────────────────────────────

def find_city(text):
    return next((c for c in CITIES if c in text), None)


def reminder_text(text):
    """'목요일 아침에 우산 챙기라고 알려 줘' → '우산 챙기기'처럼 알려 줄 내용만 남긴다."""
    t = re.sub(r"(다음\s*주\s*)?[월화수목금토일]요일|오늘|내일|모레|글피|새벽|아침|오전|점심|오후|저녁|밤", " ", text)
    t = re.sub(r"\d+\s*(분|시간)\s*(뒤|후|있다가)|\d{1,2}\s*시(\s*\d{1,2}\s*분|\s*반)?", " ", t)
    t = re.sub(r"\s*(꼭\s*)?(알려\s*줘|알려\s*주라|알려\s*줄래|리마인드\s*해\s*줘|깨워\s*줘|말해\s*줘)[.!?~ ]*$", "", t)
    t = re.sub(r"^[\s,]*(에는|에)\s+", "", t.strip())
    t = re.sub(r"(으라고|라고)$", "기", t.strip())   # 챙기라고 → 챙기기, 먹으라고 → 먹기
    t = re.sub(r"(다고|하고)$", "", t)
    return re.sub(r"\s+", " ", t).strip(" ,.") or text.strip()


def holiday_range(message, now):
    """'12월에 연휴 있어?' → 그 달의 첫날과 마지막 날. 달이 없으면 빈 인자(앞으로 1년)."""
    m = re.search(r"(\d{1,2})\s*월", message)
    if not m or not 1 <= int(m.group(1)) <= 12:
        return {}
    month = int(m.group(1))
    year = now.year if month >= now.month else now.year + 1
    last = (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)).day
    return {"from": f"{year}-{month:02d}-01", "to": f"{year}-{month:02d}-{last}"}


def rule_choose(message, now, location):
    picked = []
    if any(w in message for w in CANCEL_WORDS) and re.search(r"약속|알림|리마인드", message):
        picked.append({"name": "cancel_reminder", "args": {"query": reminder_text(message.replace("취소", ""))}})
    elif LIST_PATTERN.search(message):
        picked.append({"name": "list_reminders", "args": {}})
    elif ASK_PATTERN.search(message) and (due := when.parse_when(message, now)):
        picked.append({"name": "create_reminder", "args": {"text": reminder_text(message), "due_at": due.isoformat()}})
    else:
        day = (now + timedelta(days=when.day_offset(message, now) or 0)).date().isoformat()
        for name, words in KEYWORDS.items():
            if any(w in message for w in words):
                args = {"location": find_city(message) or location, "date": day}
                if name == "get_holidays":
                    args = holiday_range(message, now)
                picked.append({"name": name, "args": args})
    picked = picked[:MAX_TOOLS]
    if not picked:
        return ToolChoice([], 0.8, "도구 키워드가 없는 일상 대화입니다.", "rule")
    labels = ", ".join(TOOLS[p["name"]]["label"] for p in picked)
    return ToolChoice(picked, 0.75, f"'{labels}' 관련 표현이 들어 있습니다.", "rule")


# ── 약속 부탁인지 확인 ──────────────────────────────────────────────

def asks_reminder(message, now):
    """나중에 알려 달라는 부탁인지. '내일 8시에 알려 줘'는 맞고 '내일 날씨 알려 줘'는 아니다."""
    if ASK_PATTERN.search(message) or REMIND_PATTERN.search(message):
        return True
    about_info = any(w in message for words in KEYWORDS.values() for w in words)
    return bool(TELL_PATTERN.search(message) and when.parse_when(message, now) and not about_info)


def reminder_open(recent, now):
    """최근 대화에 아직 저장하지 않은 약속 부탁이 있는지. '몇 시에?' 하고 되물은 뒤의 '8시'를 받으려고 본다.
    recent 는 저장소의 메시지(role, content, meta). 모델에 보이는 최근 4개만 본다."""
    opened = False
    for m in recent[-4:]:
        meta = m.get("meta") or {}
        if m["role"] == "user":
            opened = opened or asks_reminder(m["content"], now)
        elif "create_reminder" in (meta.get("tools") or []) and meta.get("reminder_saved", True):
            opened = False   # 이미 저장했다
        elif OFFER_PATTERN.search(m["content"]):
            opened = True    # "알려 줄까?" 하고 먼저 물었다
    return opened


def may_create_reminder(message, now, still_open, history=()):
    """이번 메시지로 약속을 저장해도 되는지. 새로 부탁했거나, 끝나지 않은 부탁에 답했거나, 방금 한 부탁의 시각을 고친 말이어야 한다."""
    if asks_reminder(message, now) or (still_open and not message.rstrip().endswith("?")):
        return True
    just_asked = any(m["role"] == "user" and asks_reminder(m["content"], now) for m in history[-2:])
    return just_asked and bool(TIME_ONLY_PATTERN.fullmatch(message)) and has_time(message, now)


def has_time(text, now):
    return bool(when.parse_when(text, now) or DATE_PATTERN.search(text))


def time_known(message, history, now):
    """언제 알려 줄지 사용자가 말했는지. 새 부탁이면 그 메시지만, 이어서 답한 말이면 최근에 사용자가 한 말도 본다."""
    said = [message] if asks_reminder(message, now) else [message, *(m["content"] for m in history[-4:] if m["role"] == "user")]
    return any(has_time(text, now) for text in said)


# ── 모델 ────────────────────────────────────────────────────────────

def model_choose(message, history, now, location, llm, label=None, group=None, still_open=False):
    recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:]) or "(없음)"
    user = (f"[지금] {now.isoformat()} ({when.WEEKDAYS[now.weekday()]}요일)\n[달력]\n{when.calendar_hint(now)}\n"
            f"[사용자 지역] {location}\n[최근 대화]\n{recent}\n\n[메시지]\n{message}")
    ab_label = None
    if group:
        system, prompt, ab_label = load_ab_prompt(group)
    else:
        system, prompt = load_router_prompt(label)
    data = llm.complete_json(system, user)
    tools = []
    for t in data.get("tools") or []:
        if isinstance(t, dict) and t.get("name") in TOOLS:
            tools.append({"name": t["name"], "args": t.get("args") if isinstance(t.get("args"), dict) else {}})
    # 안전장치: 모델은 최근 대화의 지난 약속 부탁을 다시 실행하곤 한다. 이번 메시지가 부탁이 아니면 저장하지 않는다
    guard, ask_back = None, False
    if any(t["name"] == "create_reminder" for t in tools):
        if not may_create_reminder(message, now, still_open, history):
            guard = "이번 메시지에 약속을 부탁하는 말이 없어 약속을 저장하지 않았습니다."
        elif not time_known(message, history, now):   # 모델이 시각을 지어낸다. 저장하지 않고 되묻는다
            guard, ask_back = "언제 알려 줄지 말하지 않아 약속을 저장하지 않고 되묻습니다.", True
    if guard:
        tools = [t for t in tools if t["name"] != "create_reminder"]
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0))))
    result = ToolChoice(tools[:MAX_TOOLS], confidence, str(data.get("reason", "")), "model", prompt=prompt,
                        ab_label=ab_label)
    if guard:
        result.guards.append(guard)
        if ask_back:
            result.action = "clarify"
            result.question = ("사용자가 나중에 알려 달라고 부탁했지만 시각을 말하지 않아 아직 저장하지 않았다. "
                               "언제 알려 주면 되는지 날짜와 시각을 짧게 묻는다. 저장했다거나 알려 주겠다고 말하지 않는다.")

    # 안전장치: 지난 연도로 적힌 날짜는 올해로 고친다
    for t in result.tools:
        for key in ("date", "due_at", "from", "to"):
            if key in t["args"]:
                t["args"][key], fixed = when.fix_year(t["args"][key], now)
                if fixed:
                    result.guards.append(f"{t['name']} 의 {key} 연도가 지난 연도라 {now.year}년으로 고쳤습니다.")

    # 안전장치: '금요일 시험 전날'처럼 기준일에서 앞뒤로 옮기는 날짜는 코드가 계산한다. 시각은 모델 값을 둔다
    day = when.relative_day(message, now)
    for t in result.tools:
        if day and t["name"] == "create_reminder" and t["args"].get("due_at"):
            try:
                due = datetime.fromisoformat(str(t["args"]["due_at"]))
            except ValueError:
                continue
            if due.date() != day:
                t["args"]["due_at"] = due.replace(year=day.year, month=day.month, day=day.day).isoformat()
                result.guards.append(f"create_reminder 의 날짜를 계산해 {day.isoformat()} 로 고쳤습니다.")
    return result


def choose(message, history, now, location, llm, group=None, still_open=False):
    with tracing.observation("choose-tools", as_type="generation", model=llm.model,
                             input={"message": message, "location": location}) as step:
        result = _choose(message, history, now, location, llm, group, still_open)
        step.update(output={"tools": result.tools, "confidence": result.confidence, "decided_by": result.decided_by,
                            "action": result.action, "reason": result.reason, "guards": result.guards},
                    metadata={"decided_by": result.decided_by, "confidence": result.confidence},
                    prompt=result.prompt)   # 트레이스에서 쓴 프롬프트 이름과 버전이 보이게 연결한다
    return result


def _choose(message, history, now, location, llm, group=None, still_open=False):
    if getattr(llm, "can_reason", False):
        try:
            result = model_choose(message, history, now, location, llm, group=group, still_open=still_open)
        except Exception as error:  # 모델 응답이 형식에 맞지 않으면 규칙으로 대신한다
            log("WARNING", "모델 도구 선택 실패, 키워드 규칙으로 대신함", error=type(error).__name__)
            result = rule_choose(message, now, location)
            result.guards.append("모델 응답을 읽지 못해 키워드 규칙으로 골랐습니다.")
    else:
        result = rule_choose(message, now, location)

    # 안전장치: 확신이 낮으면 도구를 쓰지 않고 되묻는다
    if result.confidence < CONFIDENCE_THRESHOLD:
        result.action = "clarify"
        result.guards.append(f"확신도 {result.confidence:.2f}가 기준 {CONFIDENCE_THRESHOLD} 미만이라 도구를 쓰지 않고 되묻습니다.")
        result.tools = []

    log("INFO", "도구 선택", tools=[t["name"] for t in result.tools], confidence=round(result.confidence, 2),
        decided_by=result.decided_by, action=result.action)
    return result
