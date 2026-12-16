"""메시지 하나를 처리하는 흐름(한 턴).

① 안전장치: 위기 표현이면 정해진 안전 응답으로 끝낸다(코드 규칙).
② 도구 선택: 모델이 도구를 0~2개 고른다. 확신이 낮으면 되묻는다(router.py).
③ 도구 실행: 날씨, 미세먼지, 공휴일, 약속(tools.py).
④ 답 생성: 캐릭터 지시문 + 기억 + 도구 결과 + 최근 대화로 답을 스트리밍한다.
⑤ 기억 정리: 답을 다 보낸 뒤 같은 요청 안에서 기억 메모와 대화 요약을 갱신한다(memory.py).
   Cloud Run 기본 설정(요청 기반 과금)에서는 응답이 끝난 뒤 CPU가 거의 주어지지 않아서,
   응답 뒤 백그라운드로 돌리면 기억 정리가 멈추거나 늦어진다. 그래서 응답을 닫기 전에 처리한다.

결과는 이벤트(dict)로 하나씩 내보낸다. show_panel 이 꺼져 있으면(production) 개발용 이벤트는 아예 만들지 않는다.

Langfuse 계측(app/tracing.py): 한 턴이 트레이스 chat-turn 하나가 되고, 그 아래에
safety, choose-tools, tool:<도구 이름>, reply, memory-update, memory-summary 가 차례로 남는다.
먼저 말 걸기는 따로 트레이스 greeting 이 된다.
"""
from datetime import timedelta

from app import memory, tracing, when
from app.logs import log
from app.persona import DEFAULT_CHARACTER, build_persona
from app.router import AB_LABELS, ab_group, choose, reminder_open
from app.safety import CRISIS_REPLY, is_crisis
from app.tools import TOOLS, Context, run_tool

GREETING_GAP = timedelta(hours=6)  # 마지막 대화 뒤 이만큼 지나면 앱을 열 때 먼저 말을 건다


def system_prompt(character, now, location, memories, summary, tool_lines=(), clarify=False, question=""):
    parts = [build_persona(character),
             f"[지금] {when.label(now)} ({now.tzinfo}), 사용자 지역: {location}\n[달력]\n{when.calendar_hint(now)}"]
    block = memory.memory_block(memories, summary)
    if block:
        parts.append(block)
    if tool_lines:
        parts.append("[도구 결과]\n" + "\n".join(f"- {line}" for line in tool_lines))
    if clarify:
        parts.append("[되묻기]\n" + (question or "사용자가 무엇을 원하는지 확실하지 않다. 짧게 되물어서 확인한다."))
    return "\n\n".join(parts)


def run_turn(message, uid, llm, store, show_panel):
    with tracing.trace("chat-turn", uid, input={"message": message}) as turn:
        reply = yield from _run_turn(message, uid, llm, store, show_panel, turn)
        turn.update(output={"reply": reply})


def _run_turn(message, uid, llm, store, show_panel, turn):
    """한 턴을 처리하고, 사용자에게 보낸 답을 돌려준다(트레이스 출력용)."""
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    memories, summary, recent = memory.build_context(store, uid)
    history = [{"role": m["role"], "content": m["content"]} for m in recent]
    store.add_message(uid, "user", message)

    # ① 위기 표현
    with tracing.observation("safety", input={"message": message}) as step:
        crisis = is_crisis(message)
        step.update(output={"crisis": crisis})
    if crisis:
        turn.annotate(tags=["safety"], metadata={"safety": True})
        guards = ["위기 표현이 있어 캐릭터 설정과 상관없이 정해진 안전 응답을 보냈습니다."]
        if show_panel:
            yield {"type": "turn", "tools": [], "confidence": None, "reason": "", "decided_by": "rule",
                   "action": "safety", "guards": guards}
        yield {"type": "delta", "text": CRISIS_REPLY}
        saved = store.add_message(uid, "assistant", CRISIS_REPLY, _with_trace({"action": "safety", "guards": guards}, turn))
        log("WARNING", "위기 표현 안전 응답")
        yield {"type": "done", "message_id": saved["id"]}
        return CRISIS_REPLY

    # ② 도구 선택
    group = ab_group(uid)
    if group:   # 도구 선택 전에 붙여 이 턴의 이후 단계를 모두 그룹으로 걸러 볼 수 있게 한다
        turn.annotate(metadata={"ab_variant": group})
    choice = choose(message, history, now, settings["location"], llm, group, reminder_open(recent, now))
    if group and choice.ab_label != AB_LABELS[group]:   # 그룹의 지시문을 쓰지 못한 답. 비교할 때 뺀다
        turn.annotate(metadata={"ab_fallback": True})
    turn.annotate(tags=[t["name"] for t in choice.tools],
                  metadata={"tools": ",".join(t["name"] for t in choice.tools) or "none",
                            "confidence": round(choice.confidence, 2), "safety": False})
    if show_panel:
        yield {"type": "turn", "tools": [{"name": t["name"], "label": TOOLS[t["name"]]["label"], "args": t["args"]}
                                         for t in choice.tools],
               "confidence": choice.confidence, "reason": choice.reason, "decided_by": choice.decided_by,
               "action": choice.action, "guards": choice.guards}

    # ③ 도구 실행
    ctx = Context(store, uid, settings["location"], settings["timezone"])
    results = [run_tool(t["name"], t["args"], ctx) for t in choice.tools]
    for r in results:
        if show_panel:
            yield {"type": "tool", "name": r.name, "label": TOOLS[r.name]["label"], "ok": r.ok,
                   "summary": r.summary, "data": r.data}
        if r.ok and r.name in ("create_reminder", "cancel_reminder"):
            yield {"type": "reminder", "action": r.name, "summary": r.summary}

    # ④ 답 생성
    system = system_prompt(character, now, settings["location"], memories, summary,
                           [r.summary for r in results], clarify=choice.action == "clarify", question=choice.question)
    if show_panel:
        yield {"type": "context", "memories": [m["text"] for m in memories],
               "summary": summary["text"] if summary else None, "recent_messages": len(history)}
    reply = ""
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": message}]
    with tracing.observation("reply", as_type="generation", model=llm.model, input=messages) as step:
        for chunk in llm.chat_stream(messages):
            if not reply:
                step.first_token()
            reply += chunk
            yield {"type": "delta", "text": chunk}
        step.update(output=reply)
    meta = {"tools": [t["name"] for t in choice.tools], "confidence": choice.confidence,
            "action": choice.action, "guards": choice.guards}
    created = [r.ok for r in results if r.name == "create_reminder"]
    if created:   # 저장하지 못한 부탁이면 다음 메시지에서 이어받을 수 있게 남긴다
        meta["reminder_saved"] = any(created)
    saved = store.add_message(uid, "assistant", reply, _with_trace(meta, turn))

    # ⑤ 기억 정리
    yield {"type": "memory_start"}
    changes = memory.update_memories(store, uid, message, reply, now, llm)
    memory.maybe_summarize(store, uid, llm)
    yield {"type": "memory", "added": [m["text"] for m in changes["added"]],
           "updated": [m["text"] for m in changes["updated"]], "removed": [m["text"] for m in changes["removed"]]}
    yield {"type": "done", "message_id": saved["id"]}
    return reply


def _with_trace(meta, observation):
    """답 메시지 meta 에 트레이스 ID를 함께 저장한다. 사용자가 반응을 남기면 서버가 이 값으로 점수를 붙인다."""
    if observation.trace_id:
        meta = {**meta, "trace_id": observation.trace_id}
    return meta


def greet(uid, llm, store):
    """앱을 열 때 먼저 말을 건다. 때가 된 약속이 있거나, 대화가 처음이거나, 오래 쉬었을 때만.

    약속은 '전달됨'으로 바꾸는 데 성공한 것만 전한다. 창을 두 개 열어도 같은 약속을 두 번 전하지 않는다.
    """
    settings = store.get_settings(uid)
    character = store.get_character(uid) or DEFAULT_CHARACTER
    now = when.now_in(settings["timezone"])
    due = store.claim_due_reminders(uid, now)
    last = store.recent_messages(uid, 1)
    if not due and last and now - last[-1]["created_at"] < GREETING_GAP:
        return None

    memories, summary, _ = memory.build_context(store, uid)
    lines = [f"약속 알림: '{r['text']}' ({when.label(r['due_at'].astimezone(now.tzinfo))} 예정이었음)" for r in due]
    system = system_prompt(character, now, settings["location"], memories, summary, lines)
    guide = ["사용자가 방금 앱을 열었다. 네가 먼저 1~2문장으로 말을 건다."]
    guide.append("[도구 결과]의 약속 알림을 꼭 전한다." if due else "전할 약속은 없다. 약속이나 알림 이야기를 꺼내지 않는다.")
    guide.append("기억 메모에 오늘이거나 이미 지난 일정이 있으면 어땠는지 물어본다.")
    if not last:
        guide.append("처음 만난 사이다. 이름을 넣어 짧게 자기소개를 한다.")
    system += "\n\n[먼저 말 걸기]\n" + " ".join(guide)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "(앱을 열었다. 먼저 말을 걸어 줘)"}]
    with tracing.trace("greeting", uid, as_type="generation", model=llm.model, input=messages,
                             metadata={"reminders": len(due), "first_meeting": not last}) as step:
        text = llm.complete_text(messages)
        step.update(output=text)
    saved = store.add_message(uid, "assistant", text,
                              _with_trace({"action": "greeting", "reminders": [r["id"] for r in due]}, step))
    log("INFO", "먼저 말 걸기", reminders=len(due))
    return {"id": saved["id"], "text": text, "reminders": [r["text"] for r in due]}
