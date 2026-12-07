"""What a client needs to be pointed at this engine - for the Clients tab.

The addresses come from config (`client_endpoints`) because only whoever runs
the engine knows them: the Mac's LAN address, a name behind an ingress, a node
IP. The VS Code block is built here rather than in the page, so it has one
shape everywhere and can be tested.
"""

from __future__ import annotations

# VS Code's own bookkeeping sits on top of the prompt, so the input cap stays a
# little under the model's context: 249000 for 262K, which is what held up in
# use before this page existed.
INPUT_HEADROOM = 0.95
MAX_OUTPUT_TOKENS = 16000
FALLBACK_CTX = 32768


def endpoints(engine) -> list[dict]:
    """Where clients can reach this engine, in the order to offer them.

    With nothing configured, this machine's own address - all a client could
    use before the engine ran anywhere but the Mac.
    """
    configured = engine.client_endpoints
    if configured:
        return [{"label": e.get("label") or e["base_url"],
                 "base_url": e["base_url"],
                 "note": e.get("note") or ""} for e in configured]
    host = engine.machine.host
    return [{"label": host, "base_url": f"http://{host}:{engine.port}/v1", "note": ""}]


def live_models(infos) -> list[dict]:
    """Models a client should be offered: routable, and not a test fixture."""
    live = sorted((i for i in infos if i.routable and not i.test_only),
                  key=lambda i: i.alias)
    return [{"id": i.alias, "ctx": i.ctx, "vision": bool(i.vision),
             "reasons": bool(i.reasons)} for i in live]


def max_input_tokens(ctx: int | None) -> int:
    return int((ctx or FALLBACK_CTX) * INPUT_HEADROOM) // 1000 * 1000


def vscode_custom_models(endpoint: dict, models: list[dict], api_key: str) -> list[dict]:
    """The VS Code model list for one address: `chatLanguageModels.json`, or the
    `github.copilot.chat.customModels` setting on older VS Code."""
    base = endpoint["base_url"].rstrip("/")
    return [{
        "name": endpoint["label"],
        "vendor": "customendpoint",
        # "none" really is the value: MTPLX checks for a key, the others ignore it.
        "apiKey": api_key,
        # None of the engines speak the Responses API.
        "apiType": "chat-completions",
        "models": [{
            "id": m["id"],
            "name": m["id"],
            "url": f"{base}/chat/completions",
            "toolCalling": True,  # required for agent mode
            "vision": m["vision"],
            # Not a switch for reasoning - the engine and the model file decide
            # that. It makes VS Code send earlier reasoning back as
            # reasoning_content, which templates read, instead of only its own
            # cot_summary, which none do. A model shown its history with every
            # think block empty learns to stop thinking.
            "thinking": m["reasons"],
            "maxInputTokens": max_input_tokens(m["ctx"]),
            "maxOutputTokens": MAX_OUTPUT_TOKENS,
        } for m in models],
    }]


def vscode_capability_overrides(models: list[dict]) -> dict:
    """The `github.copilot.chat.modelCapabilityOverrides` value.

    On the Chat Completions path VS Code replays reasoning only for the rounds
    since the latest user message, unless a model has `thinkingInHistory`.
    Qwen 3.8 and Qwen4 are trained to keep their reasoning across turns.
    """
    return {m["id"]: {"thinkingInHistory": True} for m in models if m["reasons"]}


def payload(engine) -> dict:
    """Everything the Clients tab shows."""
    models = live_models(engine.infos)
    return {
        "endpoints": [dict(e, vscode=vscode_custom_models(e, models, engine.api_key))
                      for e in endpoints(engine)],
        "api_key": engine.api_key,
        "models": models,
        "vscode_overrides": vscode_capability_overrides(models),
    }
