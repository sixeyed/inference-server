"""A model can need a newer llama.cpp than the one installed.

qwen4-moe's GGUF declares the `qwen4` pre-tokenizer, which llama.cpp only knows
from 1.1.1 (build 12977). On 1.1.0 the server starts, fails to load the vocab
and exits - so the model looked available and then wasn't. The gate says so up
front instead: no fit in the listing, and a clear error at launch.

It stays out of the way when it can't tell - no llama-server installed (the
cluster engine runs none itself) or a version it can't read.
"""

import types

import pytest

from inference import engines, models, process
from inference.machine import Machine, Options, Unsupported

M4 = Machine(key="m4", chip="M4 Max", ram_gb=128, cores=16, host="mac.example.com",
             threads=12, batch=4096, ubatch=2048, cache_ram_mb=32768)


def _installed(monkeypatch, build):
    engines.installed_llama_build.cache_clear()
    monkeypatch.setattr(engines.shutil, "which",
                        lambda name: "/opt/llama-server" if build != "absent" else None)
    monkeypatch.setattr(engines, "llama_build", lambda exe: None if build == "unknown" else build)


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    engines.installed_llama_build.cache_clear()


def _needs(build):
    return types.SimpleNamespace(ALIAS="new-arch", MIN_LLAMA_BUILD=build)


def test_an_older_llama_cpp_is_named_with_what_to_do(monkeypatch):
    _installed(monkeypatch, 12774)
    reason = engines.llama_too_old(_needs(12977))
    assert "12977" in reason and "12774" in reason and "brew upgrade llama.cpp" in reason


def test_a_new_enough_llama_cpp_passes(monkeypatch):
    _installed(monkeypatch, 12977)
    assert engines.llama_too_old(_needs(12977)) is None


@pytest.mark.parametrize("build", ["absent", "unknown"])
def test_it_stays_out_of_the_way_when_it_cannot_tell(monkeypatch, build):
    _installed(monkeypatch, build)
    assert engines.llama_too_old(_needs(12977)) is None


def test_a_model_without_a_minimum_is_never_gated(monkeypatch):
    _installed(monkeypatch, 1)
    assert engines.llama_too_old(types.SimpleNamespace(ALIAS="old-arch")) is None


def test_other_engines_are_never_gated(monkeypatch):
    _installed(monkeypatch, 1)
    mtplx = types.SimpleNamespace(ALIAS="m", ENGINE="mtplx", MIN_LLAMA_BUILD=99999)
    assert engines.llama_too_old(mtplx) is None


def test_launch_refuses_qwen4_on_1_1_0(monkeypatch):
    _installed(monkeypatch, 12774)
    module = models.load_all()["qwen4-moe"]
    with pytest.raises(Unsupported, match="llama.cpp"):
        process.prepare(module, M4, Options(spec_decode=False))


def test_the_listing_shows_qwen4_as_no_fit_on_1_1_0(monkeypatch):
    _installed(monkeypatch, 12774)
    info = {i.alias: i for i in models.describe(M4)}["qwen4-moe"]
    assert info.supported is False and "llama.cpp" in info.reason


def test_qwen4_lists_on_1_1_1(monkeypatch):
    _installed(monkeypatch, 12977)
    assert {i.alias: i for i in models.describe(M4)}["qwen4-moe"].supported is True
