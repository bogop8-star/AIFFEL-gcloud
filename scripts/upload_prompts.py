"""도구 선택 지시문(router)을 Langfuse 프롬프트 관리에 올린다.

  python scripts/upload_prompts.py              # 버전 1: 지금 코드의 문장. production, staging 라벨
  python scripts/upload_prompts.py --v2         # 버전 2: 규칙 두 줄을 더한 문장. staging 라벨만 옮긴다
  python scripts/upload_prompts.py --ab 1 2     # A/B 테스트 시작: 버전 1에 prod-a, 버전 2에 prod-b 라벨
  python scripts/upload_prompts.py --ab-off     # A/B 테스트 끝: 두 라벨을 뗀다. production, staging 은 그대로 둔다

- 버전 1은 router 프롬프트가 아직 없을 때만 만든다. 다시 실행해도 버전이 늘지 않는다.
- 버전 2는 버전 1의 규칙 목록에서 confidence 줄 바로 앞에 두 규칙을 더한다. 다른 줄은 한 글자도 바꾸지 않는다.
  이미 같은 문장의 버전이 있으면 새로 만들지 않고 그 버전에 staging 라벨만 옮긴다.
- 도구 목록은 {{tools}} 변수로 두고 서비스가 채운다. 키는 .env 에서 읽고 출력하지 않는다.

근거 문서(설치된 langfuse 5.3.0): https://langfuse.com/docs/prompt-management/get-started
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_dotenv  # noqa: E402
from app.router import AB_LABELS, PROMPT_NAME, router_template  # noqa: E402

V2_RULES = [
    "- get_holidays 는 '12월', '설날'처럼 기간을 말할 때만 from, to 를 채운다. "
    "'다음 공휴일', '남은 빨간 날'처럼 기간이 없으면 인자를 비워 둔다.",
    "- '시험 전날', '출발 이틀 전'처럼 어떤 날을 기준으로 앞뒤를 말하면, "
    "먼저 [달력]에서 기준이 되는 날의 날짜를 찾고 거기서 날짜를 빼거나 더한다.",
]


def router_v2():
    lines = router_template().split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("- confidence "))
    return "\n".join(lines[:at] + V2_RULES + lines[at:])


def find_version(client, text):
    """같은 문장의 버전이 있으면 그 버전 번호. 최근 버전부터 거슬러 본다."""
    try:
        latest = client.get_prompt(PROMPT_NAME, label="latest", type="text", cache_ttl_seconds=0)
    except Exception:
        return None
    for version in range(latest.version, 0, -1):
        if client.get_prompt(PROMPT_NAME, version=version, type="text", cache_ttl_seconds=0).prompt == text:
            return version
    return None


def all_versions(client):
    meta = next(m for m in client.api.prompts.list(name=PROMPT_NAME).data if m.name == PROMPT_NAME)
    return sorted(meta.versions)


def show_labels(client):
    """버전마다 지금 붙은 라벨을 서버에서 다시 읽어 보여 준다."""
    found = {}
    for version in all_versions(client):
        found[version] = sorted(client.api.prompts.get(PROMPT_NAME, version=version).labels)
        print(f"  버전 {version}: {', '.join(found[version]) or '라벨 없음'}")
    return found


def ab_labels(client):
    """--ab A버전 B버전, --ab-off 처리. 성공하면 0."""
    if "--ab" in sys.argv:
        at = sys.argv.index("--ab")
        try:
            a, b = int(sys.argv[at + 1]), int(sys.argv[at + 2])
        except (IndexError, ValueError):
            print("버전 번호 두 개가 필요합니다. 예: --ab 1 2")
            return 1
        if a == b:
            print("A와 B는 서로 다른 버전이어야 합니다.")
            return 1
        for version, group in ((a, "a"), (b, "b")):
            client.api.prompt_version.update(PROMPT_NAME, version, new_labels=[AB_LABELS[group]])
        found = show_labels(client)
        done = AB_LABELS["a"] in found[a] and AB_LABELS["b"] in found[b]
    else:
        targets = set(AB_LABELS.values())
        for version in all_versions(client):
            attached = targets & set(client.api.prompts.get(PROMPT_NAME, version=version).labels)
            if attached:
                client.api.prompt_version.update(PROMPT_NAME, version, new_labels=[], remove_labels=sorted(attached))
        found = show_labels(client)
        done = not any(targets & set(labels) for labels in found.values())
    print("A/B 라벨을 바꿨습니다." if done else "라벨이 바뀌지 않았습니다. Langfuse > Prompts 화면에서 확인하세요.")
    return 0 if done else 1


def main():
    load_dotenv(ROOT / ".env")
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        print(".env 에 LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY 가 없습니다.")
        return 1
    from langfuse import Langfuse
    client = Langfuse(public_key=os.environ["LANGFUSE_PUBLIC_KEY"], secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                      base_url=os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))

    if "--ab" in sys.argv or "--ab-off" in sys.argv:
        return ab_labels(client)

    if "--v2" in sys.argv:
        text = router_v2()
        version = find_version(client, text)
        if version is None:
            version = client.create_prompt(name=PROMPT_NAME, prompt=text, type="text", labels=["staging"],
                                           commit_message="공휴일 기간 규칙, 전날 계산 규칙 추가").version
            print(f"{PROMPT_NAME} 버전 {version} 을 만들고 staging 라벨을 붙였습니다.")
        else:
            client.update_prompt(name=PROMPT_NAME, version=version, new_labels=["staging"])
            print(f"{PROMPT_NAME} 버전 {version} 이 이미 있어 staging 라벨만 옮겼습니다.")
    else:
        text = router_template()
        version = find_version(client, text)
        if version is None:
            version = client.create_prompt(name=PROMPT_NAME, prompt=text, type="text",
                                           labels=["production", "staging"],
                                           commit_message="app/router.py 의 router_prompt 를 옮김").version
            print(f"{PROMPT_NAME} 버전 {version} 을 만들고 production, staging 라벨을 붙였습니다.")
        else:
            print(f"{PROMPT_NAME} 버전 {version} 이 이미 있어 새로 만들지 않았습니다.")

    for label in ("production", "staging"):
        prompt = client.get_prompt(PROMPT_NAME, label=label, type="text", cache_ttl_seconds=0)
        print(f"  {label} → 버전 {prompt.version}, 변수 {prompt.variables}")
    client.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
