"""Memory sampling takes the larger of the physical footprint and RSS on macOS.

RSS misses Metal allocations, so an MLX engine holding 72GB reported 11GB. The
footprint misses mmapped files, so llama.cpp holding 45GB reported 7GB.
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


def _ps_reports(monkeypatch, kb: int):
    monkeypatch.setattr(process.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, stdout=f" {kb}\n"))


def test_sampler_takes_footprint_for_mlx(monkeypatch):
    # MLX: weights in Metal memory, in the footprint but not RSS.
    monkeypatch.setattr(process, "phys_footprint_mb_of", lambda pid: 72_000.0)
    _ps_reports(monkeypatch, 11_600 * 1024)
    assert process.rss_mb_of(123) == 72_000.0


def test_sampler_takes_rss_for_mmapped_weights(monkeypatch):
    # llama.cpp: mmapped GGUF pages in RSS but not the footprint.
    monkeypatch.setattr(process, "phys_footprint_mb_of", lambda pid: 7_000.0)
    _ps_reports(monkeypatch, 45_000 * 1024)
    assert process.rss_mb_of(123) == 45_000.0


def test_sampler_falls_back_to_ps(monkeypatch):
    monkeypatch.setattr(process, "phys_footprint_mb_of", lambda pid: None)
    monkeypatch.setattr(process.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess(a, 0, stdout=" 2048\n"))
    assert process.rss_mb_of(123) == 2.0
