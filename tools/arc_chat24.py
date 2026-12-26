#!/usr/bin/env python3
"""Replay 24 synthetic single-turn Korean questions on the local InferZero server."""
import argparse
import hashlib
import json
import time
import urllib.request as http
from pathlib import Path

QUESTIONS = [
  ('everyday','비 온 다음 날에 빨래를 실내에서 잘 말리는 요령을 한국어로 다섯 문장으로 설명해 줘.'),
 ('raid','집에서 쓰는 서버에 RAID 5가 있는데도 백업 디스크를 따로 둬야 하는 이유를 초보자에게 세 문장으로 설명해 줘.'),
 ('wifi','공유기 옆에서는 빠른데 방에서는 와이파이가 느려. 돈 들이지 않고 확인할 수 있는 방법 세 가지만 간단히 알려줘.'),
 ('plan','퇴근하고 운동할 시간이 하루 20분밖에 없어. 꾸준히 습관을 만들 수 있게 현실적인 방법을 두 문장으로 추천해 줘.'),
 ('note','저녁 약속에 15분 늦는다고 친구에게 보낼 짧고 자연스러운 카톡을 두 가지 적어줘.'),
 ('coffee','드립커피가 너무 쓰게 나왔어. 다음엔 무엇을 바꿔 보면 좋을까? 쉬운 말로 세 문장만 써줘.'),
]+ [["cook","집에 계란, 밥, 대파만 있어. 프라이팬 하나로 간단한 저녁 만드는 법을 알려 줘."],["budget","한 달 용돈이 30만 원이고 4주 동안 6만 원을 남기고 싶어. 일주일에 얼마까지 써도 될지 계산해 줘."],["book","책을 사두기만 하고 안 읽게 돼. 오늘부터 해볼 수 있는 독서 습관을 두 가지만 추천해 줘."],["cloud","구름이 흰색인 이유를 초등학생에게 설명하듯 세 문장으로 말해줘."],["meeting","비가 와서 토요일 소풍을 미룬다고 친구 단톡방에 올릴 문장을 편하게 써 줘."],["packing","가을에 1박 2일로 국내 여행을 가는데 짐을 가볍게 챙기고 싶어. 필수품 다섯 가지만 골라줘."],["keyboard","기계식 키보드의 적축과 청축 차이를 처음 사는 사람이 이해하기 쉽게 알려줘."],["photo","밤에 스마트폰으로 찍은 사진이 자꾸 흔들려. 삼각대 없이 줄일 방법이 있을까?"],["commute","버스를 25분 타고 지하철을 18분 타. 갈아타는 데 7분 걸리면 9시 약속에 10분 일찍 도착하려면 몇 시에 출발할까?"],["garden","베란다에서 키우는 바질 잎이 축 처졌어. 제일 먼저 확인할 것 세 가지만 알려 줘."],["language","‘어떻게’와 ‘어떡해’를 헷갈려. 예문 한 개씩으로 차이를 설명해 줘."],["hosting","친구 두 명이 집에 놀러 와. 준비물이 거의 필요 없는 실내 놀이를 세 가지 추천해 줘."],["fridge","냉장고에 남은 식재료를 잊고 자주 버리게 돼. 실천하기 쉬운 정리법을 추천해줘."],["sound","영상 통화를 하면 내 목소리가 메아리친대. 원인과 점검 순서를 간단히 알려줘."],["thanks","이사하는 날 도와준 친구에게 보낼 고마운 메시지 한 줄 써줘."],["sky","해가 질 때 하늘이 붉게 보이는 이유를 짧고 쉽게 설명해줘."],["desk","책상이 좁아서 물건이 계속 쌓여. 오늘 10분만 투자해서 정리하려면 어떻게 해야 할까?"],["bread","갓 구운 빵과 하루 지난 빵의 식감이 다른 이유를 쉬운 말로 설명해줘."]]

def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def get(url, obj=None):
    payload = json.dumps(obj).encode("utf-8") if obj is not None else None
    req = http.Request("http://127.0.0.1:18172" + url, data=payload,
                       headers={"Content-Type": "application/json"})
    with http.urlopen(req, timeout=180) as stream:
        return json.load(stream)


def measure():
    props = get("/props")
    if (props.get("gpus"), props.get("n_ctx"), props.get("chunk")) != (2, 65536, 2048):
        raise RuntimeError("Expected 2 GPUs, 65536 context and 2048 chunk")
    for kind, q in QUESTIONS:
        obj = dict(model="local-mistral5-nano", temperature=0, stream=False,
                   messages=[dict(role="user", content=q)], enable_thinking=False,
                   reasoning_effort="none", max_tokens=1536)
        start = time.monotonic()
        response = get("/v1/chat/completions", obj)
        delay = time.monotonic() - start
        choice = response["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage, tm = response["usage"], response["timings"]
        yield dict(kind=kind, prompt=usage["prompt_tokens"], tokens=usage["completion_tokens"],
                   cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                   reason=choice["finish_reason"], visible=len(content), elapsed_s=round(delay, 4),
                   hash=digest(content), all_hash=digest(reason + "\0" + content),
                   timings={k: tm.get(k, 0) for k in ("predicted_ms","prompt_ms","draft_n","draft_n_accepted")})


def summary(rows, ref=None):
    keys = [k for k, _ in QUESTIONS]
    for seq in (rows, ref) if ref is not None else (rows,):
        if len(keys) != 24 or [x["kind"] for x in seq] != keys:
            raise ValueError("Missing or reordered question")
        if any(x["reason"] != "stop" or x["cached"] != 0 or not x["visible"] or
               x["tokens"] <= 0 or x["timings"]["predicted_ms"] <= 0 for x in seq):
            raise ValueError("Incomplete, empty, cached or untimed result")
    tokens = sum(x["tokens"] for x in rows)
    total = sum(x["timings"]["predicted_ms"] for x in rows)
    result = dict(tokens=tokens, decode_tps=1000*tokens/total,
                  elapsed_s=sum(x["elapsed_s"] for x in rows))
    if ref is not None:
        if any(x["prompt"] != y["prompt"] for x, y in zip(rows,ref)):
            raise ValueError("Different prompt lengths")
        result["visible_matches"] = sum(x["hash"] == y["hash"] for x, y in zip(rows,ref))
        result["full_matches"] = sum(x["all_hash"] == y["all_hash"] and x["tokens"] == y["tokens"]
                                     for x, y in zip(rows,ref))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path, help="Run against the local server, create a new JSON result")
    group.add_argument("--read", type=Path, help="Summarize an existing JSON result offline")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    if args.write:
        if args.write.exists():
            parser.error("Output already exists")
        rows = list(measure())
        with args.write.open("x", encoding="utf-8") as target:
            json.dump(rows, target, indent=2)
    else:
        rows = json.loads(args.read.read_text(encoding="utf-8"))
    print(json.dumps(summary(rows, ref), indent=2))


if __name__ == "__main__":
    main()
