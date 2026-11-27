"""Steps for reasoning.feature."""

import json
import time

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

scenarios("reasoning.feature")


@pytest.fixture
def context():
    return {}


@given(parsers.parse('"{alias}" is loaded'), target_fixture="live")
def loaded(make_harness, alias):
    harness = make_harness(ui=True)
    assert harness.chat(alias)[0] == 200
    return harness


@given(parsers.parse('the config page switches reasoning "{mode}"'))
@when(parsers.parse('the config page switches reasoning "{mode}"'))
def switch(live, mode):
    status, _ = live.request("/api/settings", {"reasoning": mode})
    assert status == 200


@when("a client sends an ordinary agent turn")
def ordinary_turn(live, context):
    messages = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "fix the script"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "powershell",
                "arguments": json.dumps({"command": "pwsh run.ps1"})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    context["status"], _ = live.request(
        "/v1/chat/completions", {"model": "qwen3.8", "messages": messages})
    assert context["status"] == 200


@then("the upstream was told not to think")
def told_not_to(live):
    assert live.launcher.server.requests[-1].get("enable_thinking") is False


@then("the upstream was left to think")
def left_to_think(live):
    sent = live.launcher.server.requests[-1]
    assert "enable_thinking" not in sent, sent


@then("the trace records that the switch decided")
def trace_switch(live):
    assert live.last_trace().get("reasoning") == {
        "reasoning": "on", "override": True}


@then(parsers.parse('the settings report reasoning "{mode}"'))
def settings_report(live, mode):
    assert live.get("/api/settings")["reasoning"] == mode


@then("a reasoning event was recorded")
def event_recorded(live):
    deadline = time.monotonic() + 5
    while True:
        rows = [r for r in live.get("/api/events")["events"]
                if r["kind"] == "reasoning"]
        if rows or time.monotonic() > deadline:
            assert rows, "no event recorded"
            assert "switched on" in rows[0]["text"]
            return
        time.sleep(0.05)
