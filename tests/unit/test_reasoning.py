"""Reasoning on demand - see inference/reasoning.py for the replay evidence."""
import json

from inference import reasoning

QUIET = {"enable_thinking": False, "temperature": 0.7, "top_p": 0.8,
         "presence_penalty": 1.5}


def _turn(command, cid="c1", result="ok"):
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {
                    "name": "powershell",
                    "arguments": f'{{"command": "{command}"}}'}}]},
            {"role": "tool", "tool_call_id": cid, "content": result}]


def _convo(*turns):
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "go"}]
    for t in turns:
        msgs += t
    return msgs


def test_an_ordinary_turn_goes_without_reasoning():
    request = {"messages": _convo(_turn("git status"), _turn("git log"))}
    assert reasoning.decide(request, QUIET) == {"reasoning": "off"}
    assert request["enable_thinking"] is False
    assert request["temperature"] == 0.7


def test_the_first_repeat_gets_reasoning():
    request = {"messages": _convo(_turn("git log"), _turn("helm template"),
                                  _turn("helm template", cid="c2"))}
    assert reasoning.decide(request, QUIET) == {
        "reasoning": "on", "tool": "powershell", "repeats": 2}
    assert "enable_thinking" not in request
    assert "temperature" not in request


def test_a_long_run_is_counted():
    request = {"messages": _convo(*[_turn("x", cid=str(i)) for i in range(7)])}
    assert reasoning.decide(request, QUIET)["repeats"] == 7


def test_the_call_ids_do_not_matter_but_the_arguments_do():
    assert reasoning.repeated_calls(_convo(_turn("a", "1"), _turn("a", "2")))
    assert not reasoning.repeated_calls(_convo(_turn("a"), _turn("b")))


def _described(command, description, cid):
    import json
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {
                    "name": "powershell",
                    "arguments": json.dumps({"command": command,
                                             "description": description,
                                             "initial_wait": 300})}}]},
            {"role": "tool", "tool_call_id": cid, "content": "ok"}]


def test_a_new_description_does_not_hide_a_repeat():
    # Seen live: the same dotnet test run as "Check filter counts on clean
    # data", then "Check filter counts again".
    run = "dotnet test --filter X | Select-String included:"
    assert reasoning.repeated_calls(_convo(
        _described(run, "Check filter counts on clean data", "1"),
        _described(run, "Check filter counts again", "2")))
    assert not reasoning.repeated_calls(_convo(
        _described(run, "same words", "1"),
        _described(run + " -v d", "same words", "2")))


def _counted(n, result):
    cmd = (f"git show HEAD:BatchArchiveService.cs > e-bas{n}.cs; "
           f"Compare-Object (cat e-bas{n}.cs) (cat f.cs) | measure")
    return _described(cmd, f"Recompare, attempt {n}", f"c{n}")[:1] + [
        {"role": "tool", "tool_call_id": f"c{n}",
         "content": f"{result}\n<shellId: {500 + n} completed with exit code 0>"}]


def test_a_counter_does_not_hide_a_repeat():
    # Seen live: 21 runs, e-bas6.cs, e-bas7.cs..., the same "18" each time.
    assert reasoning.repeated_calls(_convo(
        _counted(6, "E lines: 511 | F lines: 511 | 18"),
        _counted(7, "E lines: 511 | F lines: 511 | 18"))) == {
            "tool": "powershell", "repeats": 2}


def test_paging_through_a_file_is_not_a_repeat():
    def page(start, text, cid):
        return [{"role": "assistant", "content": "", "tool_calls": [
                    {"id": cid, "type": "function", "function": {
                        "name": "view", "arguments": json.dumps(
                            {"path": "a.ps1", "view_range": [start, start + 99]})}}]},
                {"role": "tool", "tool_call_id": cid, "content": text}]
    assert not reasoning.repeated_calls(_convo(
        page(1, "param($Baseline)", "1"), page(101, "function Get-Tag {", "2")))


def test_a_counter_with_new_results_is_not_a_repeat():
    assert not reasoning.repeated_calls(_convo(
        _counted(6, "18 differences"), _counted(7, "IDENTICAL")))


def test_a_user_message_starts_afresh():
    msgs = _convo(_turn("a"), _turn("a"))
    msgs.append({"role": "user", "content": "try something else"})
    assert reasoning.repeated_calls(msgs) is None


def test_an_answer_in_between_breaks_the_run():
    msgs = _convo(_turn("a"))
    msgs.append({"role": "assistant", "content": "done"})
    msgs += _turn("a")
    assert reasoning.repeated_calls(msgs) is None


def test_parallel_calls_must_all_match():
    two = lambda x: [{"role": "assistant", "tool_calls": [
        {"id": "1", "function": {"name": "view", "arguments": "{}"}},
        {"id": "2", "function": {"name": "grep", "arguments": x}}]}]
    assert reasoning.repeated_calls(_convo(two('{"p":1}'), two('{"p":1}')))
    assert not reasoning.repeated_calls(_convo(two('{"p":1}'), two('{"p":2}')))


def test_a_client_choosing_for_itself_is_left_alone():
    for control in ({"enable_thinking": True}, {"reasoning_effort": "high"},
                    {"chat_template_kwargs": {"enable_thinking": True}}):
        request = {"messages": _convo(_turn("a")), **control}
        assert reasoning.decide(request, QUIET) is None
        assert "temperature" not in request


def test_the_clients_own_sampling_wins():
    request = {"messages": _convo(_turn("a")), "temperature": 0.2}
    reasoning.decide(request, QUIET)
    assert request["temperature"] == 0.2
    assert request["top_p"] == 0.8


def test_a_compaction_request_goes_without_reasoning():
    # VS Code's summary request: reasoning spent the cap and cut three of three
    # summaries off; without it they finished at 3-4.8k tokens.
    msgs = _convo(_turn("a"), _turn("b"))
    msgs.append({"role": "user", "content": "Please create a detailed summary "
                 "of the conversation so far. The history is being compacted"})
    request = {"messages": msgs}
    assert reasoning.decide(request, QUIET) == {"reasoning": "off"}


# The Config page's switch. Seen live: a cycle of edits that added debug lines,
# ran the script, took them out and ran it again, 29 times over - never two
# identical calls in a row, so auto never stepped in.

def _cycle():
    return _convo(_turn("add debug"), _turn("run"), _turn("remove debug", "c2"),
                  _turn("run", "c3"), _turn("add debug", "c4"))


def test_switched_on_every_request_reasons():
    request = {"messages": _cycle()}
    assert reasoning.decide(request, QUIET, "on") == {
        "reasoning": "on", "override": True}
    assert "enable_thinking" not in request
    assert "temperature" not in request


def test_switched_off_even_a_repeat_goes_without():
    request = {"messages": _convo(_turn("x"), _turn("x", "c2"))}
    assert reasoning.decide(request, QUIET, "off") == {
        "reasoning": "off", "override": True}
    assert request["enable_thinking"] is False


def test_auto_is_the_repeat_check():
    assert reasoning.decide({"messages": _cycle()}, QUIET, "auto") == {
        "reasoning": "off"}


def test_a_client_choosing_for_itself_beats_the_switch():
    request = {"messages": _cycle(), "enable_thinking": False}
    assert reasoning.decide(request, QUIET, "on") is None


def _prepare(messages, quiet, tmp_path, switch=None):
    import json
    import types
    from inference import server
    from inference.settings import Settings
    current = types.SimpleNamespace(
        upstream_model_id="qwen3.8",
        spec=types.SimpleNamespace(reasoning_on_demand=quiet))
    settings = Settings(str(tmp_path / "settings.json"))
    if switch:
        settings.set_reasoning(switch)
    body, snapshot, changed = server.prepare_upstream(
        {"model": "qwen3.8", "messages": messages}, current, repair=False,
        settings=settings, client="vscode")
    return json.loads(body), snapshot, changed


def test_prepare_upstream_turns_reasoning_off_and_traces_it(tmp_path):
    sent, snapshot, changed = _prepare(_convo(_turn("a")), QUIET, tmp_path)
    assert sent["enable_thinking"] is False
    assert changed["reasoning"] == {"reasoning": "off"}
    assert "enable_thinking" not in snapshot


def test_prepare_upstream_leaves_reasoning_on_for_a_repeat(tmp_path):
    sent, _, changed = _prepare(_convo(_turn("a"), _turn("a")), QUIET, tmp_path)
    assert "enable_thinking" not in sent
    assert changed["reasoning"]["reasoning"] == "on"


def test_a_model_without_on_demand_is_untouched(tmp_path):
    sent, _, changed = _prepare(_convo(_turn("a")), None, tmp_path)
    assert "enable_thinking" not in sent and "reasoning" not in changed


def test_prepare_upstream_follows_the_switch(tmp_path):
    sent, _, changed = _prepare(_convo(_turn("a")), QUIET, tmp_path, "on")
    assert "enable_thinking" not in sent
    assert changed["reasoning"] == {"reasoning": "on", "override": True}


def test_the_switch_persists_and_refuses_nonsense(tmp_path):
    from inference.settings import Settings
    path = str(tmp_path / "settings.json")
    Settings(path).set_reasoning("on")
    assert Settings(path).reasoning == "on"
    assert Settings(path).set_reasoning("loud") == "auto"
    assert Settings(path).reasoning == "auto"
