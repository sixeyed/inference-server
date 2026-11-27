"""Memory sampling reads the physical footprint, not RSS, on macOS.

RSS misses Metal allocations, so an MLX engine holding 72GB reported 11GB.
These run against this test process, never against a model server.
"""

import os
import subprocess
import sys

import pytest

from inference import process

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")


@darwin
def test_footprint_reads_this_process():
    mb = process.phys_footprint_mb_of(os.getpid())
    assert mb is not None and mb > 1


@darwin
def test_footprint_of_missing_pid_is_none():
    assert process.phys_footprint_mb_of(999_999_999 % 2**31) is None


def test_footprint_is_none_off_macos(monkeypatch):
    monkeypatch.setattr(process.sys, "platform", "linux")
    assert process.phys_footprint_mb_of(os.getpid()) is None


def test_sampler_prefers_footprint(monkeypatch):
    monkeypatch.setattr(process, "phys_footprint_mb_of", lambda pid: 72_000.0)
    monkeypatch.setattr(process.subprocess, "run",
                        lambda *a, **k: pytest.fail("ps should not run"))
    assert process.rss_mb_of(123) == 72_000.0


def test_sampler_falls_back_to_ps(monkeypatch):
    monkeypatch.setattr(process, "phys_footprint_mb_of", lambda pid: None)
    monkeypatch.setattr(process.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, stdout=" 2048\n"))
    assert process.rss_mb_of(123) == 2.0
