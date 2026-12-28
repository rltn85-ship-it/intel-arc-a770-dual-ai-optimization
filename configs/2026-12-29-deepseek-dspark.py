"""Reference adapter for the custom InferZero DSpark build. No network I/O."""

ALIAS = "local-deepseek-v41-iq1s"
ENV = {
    "ARC_MTP_AUTO": "0", "IZ_SP_REPORT": "1", "IZ_SP_CONF": "45",
    "IZ_SP_FIRST": "1", "IZ_SP_TILES": "2", "IZ_SP_G8": "1",
    "IZ_SP_DDR": "3", "IZ_SP_MIN_PROMPT": "2048",
    "ARC_DRIVER_RESERVE_GB": "0.3125", "DS_SHARED_OWNER": "1",
    "ARC_TP_SH_SPLIT": "1", "DS_HALF_ATTN": "1",
    "L4_DIRECT": "1", "L4_PEER": "1",
}


def request_settings(payload):
    """Apply only on the dedicated DeepSeek agent route. Preserve tools."""
    if payload.get("model") != ALIAS:
        raise ValueError("Unexpected model on DeepSeek route")
    options = dict(payload.get("chat_template_kwargs") or {})
    options["enable_thinking"] = False
    return dict(payload, temperature=0, reasoning_effort="none",
                chat_template_kwargs=options)


def inventory_prompt(count):
    if count not in (220, 420, 800):
        raise ValueError("Use one of the three benchmark sizes")
    return (f"{count}개. 다음은 재고 기록이야. 마지막 항목의 번호와 수량을 말하고 수량을 두 배로 늘리는 계산을 설명해 줘.\n"
            + "".join(f"항목 {i} 수량 {i*3}개\n" for i in range(1, count+1)))


if __name__ == "__main__":
    import json
    for count in (220, 420, 800):
        print(json.dumps(request_settings({
            "model": ALIAS, "seed": 1214, "max_tokens": 96,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": inventory_prompt(count)}],
        }), ensure_ascii=False))
