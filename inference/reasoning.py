"""Reasoning on demand: think only when the agent starts repeating itself.

Qwen3.8 on MTPLX runs with reasoning on at low effort, because with it off the
model fixates. Replaying the requests where VS Code sessions had looped
(25-73 identical calls in a row), against the 8-bit build:

    copies of the call already in context:   1        2        4
    reasoning off - repeated it            18/24      -      24/24
    reasoning low - repeated it             8/24     1/24     0/24

Off, a loop that has started is close to certain to continue. Low mostly breaks
it, and from two copies in, nearly always - often by stopping to say it was
stuck.

But on ordinary turns the reasoning is mostly cost. Over one evening's sessions
(189 turns) it was 135k of 184k output tokens - about an hour of decode at ~34
tok/s - and replaying a sample of 32 turns with it off took 6.4k output tokens
against 26k, with tool choices that were as plausible (half picked the same
tool; the rest a reasonable alternative - grep where it had used powershell,
answering where it had checked once more). Off also fixed the two failures
reasoning had caused: a 6,000-token planning runaway that hit the cap with no
answer, and VS Code's compaction requests, which reasoning cut off mid-summary
three times out of three.

So the server keeps reasoning on, and the engine turns it off per request -
MTPLX honours `enable_thinking: false` from the client when the server runs it
on, though not the other way round. A request gets reasoning only when the
conversation's latest tool calls are the same call repeated: the point where
the replays show it earns its cost.
"""

from __future__ import annotations

import json
import re

# Identical tool-call turns in a row, counting the latest, before a request
# gets reasoning. Two is the first repeat.
REPEATS_TO_THINK = 2


# Arguments that only label a call for the user - VS Code's powershell tool
# asks for a `description`, run_in_terminal for an `explanation` and `goal`.
# The model rewords them on a repeat ("Check filter counts", then "Check filter
# counts again"), so they are left out of the comparison: the call is the same.
_LABELS = ("description", "explanation", "goal")


def _arguments(raw):
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return raw
    if not isinstance(args, dict):
        return raw
    return json.dumps({k: v for k, v in args.items() if k not in _LABELS},
                      sort_keys=True)


def _calls(message: dict) -> str:
    """One assistant turn's tool calls as a comparable string, ids and labels
    aside."""
    return json.dumps([
        [(c.get("function") or {}).get("name"),
         _arguments((c.get("function") or {}).get("arguments"))]
        for c in message.get("tool_calls") or [] if isinstance(c, dict)
    ])


_NUMBER = re.compile(r"\d+")


def _masked(text: str) -> str:
    return _NUMBER.sub("#", text)


def _results(messages: list) -> str:
    """A turn's tool results as one comparable string."""
    return json.dumps([str(m.get("content")) for m in messages])


def repeated_calls(messages: list) -> dict | None:
    """The run of repeated tool-call turns the conversation ends on, if any.

    Walks back from the end over assistant tool-call turns and their results.
    A user message ends the walk - a new instruction is a new start - and so
    does an assistant turn without calls. Returns None for a run shorter than
    REPEATS_TO_THINK, else {"tool": ..., "repeats": n}.

    A turn repeats the latest one if its calls are identical, or if its calls
    and its results are both the same once every number is masked. Seen live:
    the same file comparison run 21 times, each writing to a temp file one
    number higher - e-bas6.cs, e-bas7.cs - described as "sixth attempt",
    "seventh attempt", and returning the same "18" every time. The counter hid
    it from an exact match. Requiring the results to agree too is what keeps
    paging through a file - lines 1-100, then 101-200 - from counting: the
    numbers differ, but so does what comes back.
    """
    turns = []  # (calls message, its results), latest first
    pending = []
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            break
        role = message.get("role")
        if role == "tool":
            pending.insert(0, message)
            continue
        if role != "assistant" or not message.get("tool_calls"):
            break
        turns.append((message, pending))
        pending = []

    if not turns:
        return None
    latest, latest_results = turns[0]
    exact = _calls(latest)
    # Only with results to compare: the masked match leans on them.
    fuzzy = ((_masked(exact), _masked(_results(latest_results)))
             if latest_results else None)
    run = 0
    for message, results in turns:
        this = _calls(message)
        if this != exact and (fuzzy is None or (
                _masked(this), _masked(_results(results))) != fuzzy):
            break
        run += 1
    if run < REPEATS_TO_THINK:
        return None
    tool = ((latest["tool_calls"][0] or {}).get("function") or {}).get("name")
    return {"tool": tool, "repeats": run}


# What a client sends to choose reasoning itself. If any is there, the engine
# leaves the request alone.
_CLIENT_CONTROLS = ("enable_thinking", "reasoning_effort", "reasoning",
                    "thinking")


def decide(request: dict, quiet: dict, override: str = "auto") -> dict | None:
    """Apply reasoning on demand to a request in place. Returns what was done.

    `quiet` is what to send for a turn without reasoning: `enable_thinking:
    false` and the model's non-thinking sampling. `override` is the switch on
    the Config page: `on` or `off` decide every request, ahead of the repeat
    check - it is the way out of a loop the check does not see, like a cycle
    of edits that undo each other. Only a client that chose for itself is
    left alone either way.

    None when the client chose, else {"reasoning": "off"|"on"} with the run
    that triggered it, or `"override": True` when the switch decided.
    """
    if any(k in request for k in _CLIENT_CONTROLS):
        return None
    kwargs = request.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return None

    if override == "on":
        return {"reasoning": "on", "override": True}
    run = None if override == "off" else repeated_calls(
        request.get("messages") or [])
    if run:
        return {"reasoning": "on", **run}
    # The client's own sampling wins - only what it left unset is filled in.
    # (VS Code's temperature and top_p are stripped before this, by setting.)
    for key, value in quiet.items():
        request.setdefault(key, value)
    if override == "off":
        return {"reasoning": "off", "override": True}
    return {"reasoning": "off"}
