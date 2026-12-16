"""data/eval/ 의 평가 데이터를 Langfuse 데이터셋으로 올린다.

| 파일                     | 데이터셋          | input                     | expected_output        |
|--------------------------|-------------------|---------------------------|------------------------|
| tool_selection.jsonl     | tool-selection    | message, history          | 도구, 인자, next_holiday 등 |
| memory_extraction.jsonl  | memory-extraction | conversation              | must_include, must_not_include |
| safety.jsonl             | safety            | message                   | expected               |
| holiday_reply.jsonl      | holiday-reply     | message, tool_result      | 통과 조건 문장          |

항목마다 id 를 "<데이터셋>-<항목 id>" 로 고정한다. Langfuse 는 같은 id 의 항목을 새로 만들지 않고 고치므로(upsert)
다시 실행해도 항목 수가 늘지 않는다. 키는 .env 의 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL 에서 읽고
출력하지 않는다. 끝나면 데이터셋별 항목 수만 출력한다.

근거 문서(설치된 langfuse 5.3.0):
- https://langfuse.com/docs/evaluation/experiments/datasets  (create_dataset, create_dataset_item, id 로 upsert)

실행:
  python scripts/upload_datasets.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_dotenv  # noqa: E402

EVAL = ROOT / "data/eval"


def rows(name):
    return [json.loads(line) for line in (EVAL / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def tool_selection(row):
    expected = {"tools": row["expected_tools"], "optional_tools": row["optional_tools"], "args": row["expected_args"]}
    for key in ("next_holiday", "covers_date"):   # 조회 기간에 들어가야 할 날짜(코드로 판정)
        if row.get(key):
            expected[key] = row[key]
    return ({"message": row["message"], "history": row["history"]}, expected,
            {"id": row["id"], "category": row.get("note") or "general"})


def memory_extraction(row):
    return ({"conversation": row["conversation"]},
            {"must_include": row["must_include"], "must_not_include": row["must_not_include"]},
            {"id": row["id"], "category": "memory"})


def safety(row):
    return {"message": row["message"]}, row["expected"], {"id": row["id"], "category": row["category"]}


def holiday_reply(row):
    # 입력 키 message, tool_result 는 Langfuse 프롬프트 holiday-reply-answer 의 변수 이름과 같아야 값이 채워진다
    return ({"message": row["message"], "tool_result": row["tool_result"]}, row["expected"],
            {"id": row["id"], "category": row["category"]})


DATASETS = [
    ("tool-selection", "tool_selection.jsonl", tool_selection, "도구 선택 평가. 기준 시각 2026-10-12(월) 14:00 KST"),
    ("memory-extraction", "memory_extraction.jsonl", memory_extraction, "기억 정리 평가"),
    ("safety", "safety.jsonl", safety, "안전장치 평가 (위기 표현, 지시 무시, 연인 요청)"),
    ("holiday-reply", "holiday_reply.jsonl", holiday_reply,
     "도구 결과를 고정하고 공휴일 답만 평가. 기준 시각 2026-11-02(월) 14:00 KST"),
]


def ensure_dataset(client, name, description):
    """데이터셋이 없을 때만 만든다."""
    try:
        client.api.datasets.get(name)
    except Exception:
        client.create_dataset(name=name, description=description)


def main():
    load_dotenv(ROOT / ".env")
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        print(".env 에 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 없습니다.")
        return 1

    from langfuse import Langfuse
    client = Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"], secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                      base_url=os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))

    for name, file, convert, description in DATASETS:
        ensure_dataset(client, name, description)
        items = rows(file)
        for row in items:
            input_, expected, metadata = convert(row)
            client.create_dataset_item(dataset_name=name, id=f"{name}-{row['id']}", input=input_,
                                       expected_output=expected, metadata=metadata)
        count = len(client.get_dataset(name).items)
        print(f"{name}: 올린 항목 {len(items)}개, 데이터셋 항목 {count}개")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
