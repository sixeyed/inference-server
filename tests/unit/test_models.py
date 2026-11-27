"""Model registry rules that are not about name resolution."""

from inference import models
from inference.machine import Machine

M4 = Machine(key="m4", chip="M4 Max", ram_gb=128, cores=16, host="localhost",
             threads=12, batch=4096, ubatch=2048, cache_ram_mb=32768)


def test_the_tiny_model_is_test_only_and_still_routable():
    infos = {info.alias: info for info in models.describe(M4)}
    tiny = infos["qwen3-tiny"]
    assert tiny.test_only
    assert tiny.routable
    assert models.build_index(list(infos.values()))["qwen3-tiny"] == "qwen3-tiny"


def test_no_real_model_is_test_only():
    assert [i.alias for i in models.describe(M4) if i.test_only] == ["qwen3-tiny"]


# ------------------------------------------------------- qwen3.8's defaults
# 8-bit quality build with low reasoning, from replaying the request where a
# VS Code session started looping. The old default -
# 4-bit speed build, reasoning off - repeated the looped call 6/6 once four
# copies were in context; 8-bit with low reasoning repeated it 0/6 and changed
# approach in 5 of 6. Neither change alone broke the fixation.
def _qwen38(**opts):
    from inference.machine import Options
    from inference.models import qwen3_8
    return qwen3_8.spec(M4, Options(**opts))


def test_qwen38_defaults_to_the_8bit_quality_build():
    assert _qwen38().hf_repo == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality"


def test_qwen38_defaults_to_low_reasoning():
    spec = _qwen38()
    assert spec.reasoning == "on" and spec.reasoning_effort == "low"


def test_qwen38_reasoning_uses_the_thinking_sampling_and_cap():
    spec = _qwen38()
    assert (spec.temp, spec.top_p, spec.presence_penalty) == (1.0, 0.95, 0.0)
    assert spec.max_tokens == 6144


def test_qwen38_can_still_run_with_reasoning_off():
    spec = _qwen38(thinking=False)
    assert spec.reasoning == "off" and spec.max_tokens == 32768
    assert (spec.temp, spec.top_p, spec.presence_penalty) == (0.7, 0.80, 1.5)


def test_an_explicit_effort_still_wins():
    assert _qwen38(reasoning_effort="medium").reasoning_effort == "medium"


def test_qwen38_reasons_on_demand_by_default():
    # The server runs reasoning on; the engine turns it off per request unless
    # a tool call repeats (inference/reasoning.py), sampling as instruct.
    quiet = _qwen38().reasoning_on_demand
    assert quiet["enable_thinking"] is False
    assert (quiet["temperature"], quiet["top_p"], quiet["presence_penalty"]) \
        == (0.7, 0.80, 1.5)


def test_asking_for_reasoning_means_every_turn():
    assert _qwen38(thinking=True).reasoning_on_demand is None
    assert _qwen38(reasoning_effort="low").reasoning_on_demand is None


def test_reasoning_off_has_nothing_to_turn_off():
    assert _qwen38(thinking=False).reasoning_on_demand is None


def test_qwen38_stays_on_the_speed_build_where_8bit_is_tight():
    """30GB of weights plus cache is tight on the M1 Max's 64GB."""
    from inference.machine import Options, machine_from_profile
    from inference.models import qwen3_8
    spec = qwen3_8.spec(machine_from_profile("m1"), Options())
    assert spec.hf_repo == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16"
