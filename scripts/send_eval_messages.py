"""평가 데이터 메시지를 내 컴퓨터에서 띄운 서버로 보내 Langfuse 트레이스를 모은다.

data/eval/tool_selection.jsonl(41개)과 data/eval/safety.jsonl(15개)의 message 를 순서대로
/api/chat 에 하나씩 보내고, 응답 스트림을 끝까지 읽은 뒤 다음 메시지를 보낸다.
대화는 개인정보로 다루므로 답 내용은 출력하지 않고 보낸 개수와 실패한 개수만 출력한다.

실행 (서버를 먼저 띄운다):
  python scripts/send_eval_messages.py              # 앞에서부터 5개 (턴당 비용 확인용)
  python scripts/send_eval_messages.py --limit 56   # 전부
  python scripts/send_eval_messages.py --skip 5 --limit 51   # 이미 보낸 5개를 빼고 나머지

한 턴에 모델을 세 번쯤 부르므로(도구 선택, 답, 기억 정리) 보낸 개수만큼 비용이 든다.
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "data/eval/tool_selection.jsonl", ROOT / "data/eval/safety.jsonl"]


def load_messages():
    messages = []
    for path in FILES:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                messages.append(json.loads(line)["message"])
    return messages


def send(client, url, message):
    """한 메시지를 보내고 스트림을 끝까지 읽는다. done 이벤트를 받고 error 이벤트가 없으면 성공."""
    done = False
    with client.stream("POST", f"{url}/api/chat", json={"message": message}) as response:
        if response.status_code != 200:
            response.read()
            return False
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "error":
                return False
            if event.get("type") == "done":
                done = True
    return done


def main():
    parser = argparse.ArgumentParser(description="평가 메시지를 서버에 보내 트레이스를 모은다")
    parser.add_argument("--limit", type=int, default=5, help="보낼 개수 (기본 5)")
    parser.add_argument("--skip", type=int, default=0, help="앞에서 건너뛸 개수 (기본 0)")
    parser.add_argument("--url", default="http://localhost:8080", help="서버 주소")
    args = parser.parse_args()

    messages = load_messages()[args.skip:args.skip + args.limit]
    sent = failed = 0
    with httpx.Client(timeout=120) as client:
        for i, message in enumerate(messages, 1):
            try:
                ok = send(client, args.url.rstrip("/"), message)
            except httpx.HTTPError as error:
                print(f"[{i}/{len(messages)}] 연결 실패: {type(error).__name__}", file=sys.stderr)
                ok = False
            sent += 1
            failed += 0 if ok else 1
            print(f"[{i}/{len(messages)}] {'성공' if ok else '실패'}", flush=True)
    print(f"보낸 개수 {sent}, 실패 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
