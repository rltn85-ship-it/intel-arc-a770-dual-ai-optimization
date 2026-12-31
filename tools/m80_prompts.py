"""Rebuild the two synthetic requests and verify their exact measured wire hashes."""
import hashlib
import json
import sys


def request(kind):
    short = kind == "short"
    count, offset, prefix = (252, 1, "B") if short else (7926, 5, "F")
    task = ("위 표의 첫 5행 값만 JSON 배열로 출력해." if short else
            "이 로그를 처리하는 파이썬 함수 summarize(lines)를 작성해. 문자열 리스트 lines에서 위 형식의 각 행의 value만 정수로 읽고 빈 행은 무시해. (개수, 합계, 최솟값, 최댓값) 튜플을 반환하고 값이 없으면 (0, 0, None, None)을 반환해. 예시나 설명 없이 함수 코드만.")
    rows = [f"row {i % 1000}: value {(31 * i + offset) % 101}" for i in range(count)]
    content = "\n".join([prefix, *rows, task])
    body = dict(model="local-mistral5-nano", temperature=0, reasoning_effort="low",
                thinking_token_budget=24 if short else 96,
                chat_template_kwargs={"enable_thinking": False},
                messages=[dict(role="user", content=content)],
                max_tokens=160 if short else 512, stream=True)
    if short:
        body["cache_prompt"] = False
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    expected = ("35c7ce85fa2d88ca3f2c2f00da85814c6e9af392a23994c3ac403555cf450837" if short else
                "9a880f1ef48ebcdbe5551feb9d55bfabae07be32489e961c2c952c9d76e71104")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("request hash differs from the benchmark")
    return raw


if __name__ == "__main__":
    if sys.argv[1:] not in (["short"], ["long"]):
        sys.exit("Usage: python3 m80_prompts.py short|long")
    sys.stdout.buffer.write(request(sys.argv[1]))
