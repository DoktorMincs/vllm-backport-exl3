# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine-core stall sentinel: one warning per stall episode.

The failure class it reports -- requests held, core alive, stepping stopped --
emits nothing else in V1, so the checks here are about silence as much as
about the warning: no output on a prefill that keeps completing steps, none
without live requests, none before the threshold.
"""

import time

import pytest

import vllm.envs as envs
from vllm.v1.engine import core as core_module
from vllm.v1.engine.core import _StallSentinel

CHECK_INTERVAL_S = 0.01


@pytest.fixture
def warnings(monkeypatch):
    recorded: list[str] = []

    def _warn(msg, *args, **kwargs):
        recorded.append(msg % args)

    monkeypatch.setattr(core_module.logger, "warning", _warn)
    return recorded


@pytest.fixture
def sentinels():
    """Tracks every sentinel a test builds so its thread is always stopped."""
    built: list[_StallSentinel] = []
    yield built
    for sentinel in built:
        sentinel.stop()
        sentinel._thread.join(timeout=2)


def _build(built, get_counts, threshold_s):
    sentinel = _StallSentinel(
        get_counts, threshold_s=threshold_s, check_interval_s=CHECK_INTERVAL_S
    )
    built.append(sentinel)
    return sentinel


def _wait_for(predicate, timeout=2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_warns_once_per_episode_and_again_after_a_completed_step(warnings, sentinels):
    # threshold 0: the first tick is already past it, so this is not a
    # timing race -- only the episode bookkeeping is under test.
    sentinel = _build(sentinels, lambda: (1, 0), threshold_s=0.0)

    assert _wait_for(lambda: len(warnings) == 1), warnings
    assert "1 running / 0 waiting" in warnings[0]
    assert "threshold 0 s" in warnings[0]

    # Five more ticks inside the same episode: still one line.
    time.sleep(5 * CHECK_INTERVAL_S + 0.02)
    assert len(warnings) == 1

    # A completed step ends the episode; the next stall is reported again.
    sentinel.step_done()
    assert _wait_for(lambda: len(warnings) == 2), warnings


def test_no_warning_without_live_requests(warnings, sentinels):
    _build(sentinels, lambda: (0, 0), threshold_s=0.0)
    time.sleep(5 * CHECK_INTERVAL_S + 0.02)
    assert warnings == []


def test_no_warning_before_the_threshold(warnings, sentinels):
    _build(sentinels, lambda: (3, 2), threshold_s=60.0)
    time.sleep(5 * CHECK_INTERVAL_S + 0.02)
    assert warnings == []


def test_a_failing_count_read_never_kills_the_sentinel(warnings, sentinels):
    def _boom():
        raise RuntimeError("scheduler went away")

    sentinel = _build(sentinels, _boom, threshold_s=0.0)
    time.sleep(5 * CHECK_INTERVAL_S + 0.02)

    assert warnings == []
    assert sentinel._thread.is_alive()


def test_stop_ends_the_thread(sentinels):
    sentinel = _build(sentinels, lambda: (1, 1), threshold_s=0.0)
    sentinel.stop()
    sentinel._thread.join(timeout=2)
    assert not sentinel._thread.is_alive()


def test_env_knob_is_off_by_default_and_reads_seconds(monkeypatch):
    getter = envs.environment_variables["VLLM_ENGINE_STALL_SENTINEL_S"]
    monkeypatch.delenv("VLLM_ENGINE_STALL_SENTINEL_S", raising=False)
    assert getter() == 0.0

    monkeypatch.setenv("VLLM_ENGINE_STALL_SENTINEL_S", "45")
    assert getter() == 45.0


def test_knob_is_excluded_from_the_compile_cache_key(monkeypatch):
    # The sentinel is runtime-only: hashing its threshold would make turning
    # it on invalidate the torch.compile cache and cold-start compilation.
    monkeypatch.setenv("VLLM_ENGINE_STALL_SENTINEL_S", "45")
    assert "VLLM_ENGINE_STALL_SENTINEL_S" not in envs.compile_factors()
