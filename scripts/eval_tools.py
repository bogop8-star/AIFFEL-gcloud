"""도구 선택 평가. data/eval/tool_selection.jsonl 의 메시지마다 고른 도구와 핵심 인자가 정답과 맞는지 센다.

실행:
  python scripts/eval_tools.py            # .env 의 LLM 으로 모델 선택기를 평가 (호출 40번, 비용 발생)
  python scripts/eval_tools.py --rule     # 키워드 규칙 선택기를 평가 (비용 없음)
  python scripts/eval_tools.py --label staging                    # Langfuse router 프롬프트의 staging 라벨로 평가
  python scripts/eval_tools.py --label staging --run router-v2-1  # Langfuse tool-selection 데이터셋 실험으로 기록

--label 이 없으면 코드 속 지시문(router_prompt)으로 평가한다. --run 을 주면 Langfuse 데이터셋 tool-selection 의 항목으로
run_experiment 를 돌리고, 도구 정답(tools-correct)과 도구와 인자 모두 정답(args-correct)을 코드 평가자로 점수에 남긴다.

정답의 날짜와 시각은 '2026-10-12(월) 14:00 한국 시간'을 지금으로 보고 만들었다. 평가도 그 시각을 지금으로 쓴다.
"""
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import tracing  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.llm import make_llm  # noqa: E402
from app.router import model_choose, rule_choose  # noqa: E402

NOW = datetime.fromisoformat("2026-10-12T14:00:00+09:00")
LOCATION = "서울"


def args_match(expected, actual):
    """정답에 적힌 인자만 비교한다. due_at 은 분 단위까지 같은 시각이면 맞다."""
    wrong = []
    for key, want in expected.items():
        got = actual.get(key)
        if key == "due_at":
            try:
                same = datetime.fromisoformat(str(got)).replace(tzinfo=None, second=0) == datetime.fromisoformat(want)
            except ValueError:
                same = False
        elif key in ("from", "to"):
            same = str(got or "")[:7] == want[:7]   # 월까지만 비교
        elif key == "day":   # 정답은 '오늘로부터 며칠 뒤', 결과는 date(YYYY-MM-DD)
            try:
                same = (datetime.fromisoformat(str(actual.get("date"))).date() - NOW.date()).days == want
            except ValueError:
                same = False
            got = actual.get("date")
        else:
            same = want in str(got or "")
        if not same:
            wrong.append(f"{key}: 정답 {want}, 결과 {got}")
    return wrong


def holiday_range(args):
    """get_holidays 가 실제로 조회할 기간. 인자가 없거나 틀리면 도구처럼 오늘부터 1년으로 본다."""
    today = NOW.date()
    try:
        start = date.fromisoformat(str(args.get("from") or today.isoformat())[:10])
        end = date.fromisoformat(str(args.get("to") or (today + timedelta(days=365)).isoformat())[:10])
    except ValueError:
        start, end = today, today + timedelta(days=365)
    return start, end


def covers(row, tools):
    """다음 공휴일(next_holiday)이나 꼭 들어가야 할 날짜(covers_date)가 get_holidays 조회 기간에 들어가는지 본다.
    정답 기간을 정해 두면 다른 올바른 기간(예: 인자 없이 1년)도 오답이 되므로, 날짜 포함 여부만 코드로 판정한다."""
    want = row.get("next_holiday") or row.get("covers_date")
    if not want:
        return []
    ranges = [holiday_range(t["args"]) for t in tools if t["name"] == "get_holidays"]
    if any(start <= date.fromisoformat(want) <= end for start, end in ranges):
        return []
    shown = ", ".join(f"{s}~{e}" for s, e in ranges) or "조회 없음"
    return [f"조회 기간에 {want} 없음: {shown}"]


def option(name):
    """--name 값. 없으면 None."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv and sys.argv.index(name) + 1 < len(sys.argv) else None


def grade(row, choice):
    """(도구가 맞는지, 틀린 인자 설명 목록). row 는 expected_tools, optional_tools, expected_args 를 가진다."""
    picked = {t["name"] for t in choice.tools}
    required, optional = set(row["expected_tools"]), set(row["optional_tools"])
    tools_right = required <= picked <= required | optional
    wrong = []
    if tools_right:
        got = {t["name"]: t["args"] for t in choice.tools}
        for name, expected in row["expected_args"].items():
            wrong += args_match(expected, got.get(name, {}))
        wrong += covers(row, choice.tools)
    return tools_right, wrong


def row_from_item(expected):
    """Langfuse 데이터셋 항목의 expected_output 을 jsonl 한 줄과 같은 모양으로 바꾼다."""
    return {"expected_tools": expected.get("tools", []), "optional_tools": expected.get("optional_tools", []),
            "expected_args": expected.get("args", {}), "next_holiday": expected.get("next_holiday"),
            "covers_date": expected.get("covers_date")}


def run_experiment(run_name, label, llm):
    """tool-selection 데이터셋으로 Langfuse 실험을 돌린다. 항목마다 choose-tools generation 에 프롬프트 버전을 연결한다."""
    from langfuse.experiment import Evaluation

    def task(*, item, **kwargs):
        message, history = item.input["message"], item.input.get("history", [])
        with tracing.observation("choose-tools", as_type="generation", model=llm.model,
                                 input={"message": message, "now": NOW.isoformat()}) as step:
            choice = model_choose(message, history, NOW, LOCATION, llm, label=label)
            step.update(output={"tools": choice.tools, "confidence": choice.confidence, "reason": choice.reason},
                        prompt=choice.prompt)
        return {"tools": choice.tools, "confidence": choice.confidence, "reason": choice.reason}

    class Choice:  # grade() 가 읽는 모양
        def __init__(self, tools):
            self.tools = tools

    def tools_correct(*, output, expected_output, **kwargs):
        right, _ = grade(row_from_item(expected_output), Choice(output["tools"]))
        return Evaluation(name="tools-correct", value=right, data_type="BOOLEAN")

    def args_correct(*, output, expected_output, **kwargs):
        right, wrong = grade(row_from_item(expected_output), Choice(output["tools"]))
        return Evaluation(name="args-correct", value=right and not wrong, data_type="BOOLEAN",
                          comment="; ".join(wrong) or None)

    dataset = tracing._client.get_dataset("tool-selection")
    result = dataset.run_experiment(name=run_name, run_name=run_name, task=task,
                                    evaluators=[tools_correct, args_correct], max_concurrency=5,
                                    metadata={"prompt_label": label, "model": llm.model})
    tracing.flush()
    counts = {"tools-correct": 0, "args-correct": 0}
    failures = []
    for item_result in result.item_results:
        values = {e.name: e.value for e in item_result.evaluations}
        for name in counts:
            counts[name] += 1 if values.get(name) else 0
        if not values.get("args-correct"):
            meta = item_result.item.metadata or {}
            comment = next((e.comment for e in item_result.evaluations if e.name == "args-correct" and e.comment), "")
            picked = [t["name"] for t in (item_result.output or {}).get("tools", [])]
            detail = comment or f"결과 {picked or '도구 없음'}"
            failures.append(f"  {meta.get('id', '?')} {item_result.item.input['message']}  →  {detail}")
    n = len(result.item_results)
    print(f"[실험 {run_name}, 라벨 {label}, 모델 {llm.model}] 도구 정답 {counts['tools-correct']}/{n}, "
          f"도구와 인자 모두 정답 {counts['args-correct']}/{n}")
    print("\n".join(sorted(failures)))


def main():
    use_rule = "--rule" in sys.argv
    label, run_name = option("--label"), option("--run")
    llm = None if use_rule else make_llm(load_settings())
    if llm is not None and not llm.can_reason:
        print("LLM_PROVIDER=fake 에서는 모델 평가를 할 수 없습니다. --rule 로 실행하세요.")
        return
    if label or run_name:
        tracing.setup()   # Langfuse 프롬프트와 데이터셋을 쓰려면 키가 필요하다
        if not tracing.enabled():
            print(".env 에 Langfuse 키가 없어 --label, --run 을 쓸 수 없습니다.")
            return
    if run_name:
        run_experiment(run_name, label or "staging", llm)
        return

    rows = [json.loads(line) for line in (ROOT / "data/eval/tool_selection.jsonl").read_text(encoding="utf-8").splitlines()]
    tool_ok = args_ok = 0
    failures = []
    version = None
    for row in rows:
        if use_rule:
            choice = rule_choose(row["message"], NOW, LOCATION)
        else:
            choice = model_choose(row["message"], row["history"], NOW, LOCATION, llm, label=label)
            version = getattr(choice.prompt, "version", version)
        tools_right, wrong = grade(row, choice)
        tool_ok += 1 if tools_right else 0
        args_ok += 1 if tools_right and not wrong else 0
        if not tools_right or wrong:
            failures.append((row, sorted({t["name"] for t in choice.tools}), wrong, choice.confidence))

    n = len(rows)
    who = "키워드 규칙" if use_rule else f"모델 {llm.model}"
    if label:
        who += f", 라벨 {label}" + (f"(router 버전 {version})" if version else "(가져오지 못해 코드 속 지시문)")
    print(f"[{who}] 도구 정답 {tool_ok}/{n}, 도구와 인자 모두 정답 {args_ok}/{n}")
    for row, picked, wrong, conf in failures:
        detail = "; ".join(wrong) if wrong else f"정답 {row['expected_tools'] or '도구 없음'}, 결과 {picked or '도구 없음'}"
        print(f"  {row['id']} {row['message']}  →  {detail}  (확신도 {conf:.2f})")


if __name__ == "__main__":
    main()
