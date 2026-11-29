# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ``_prepare_dflash_inputs_kernel`` BLOCK_SIZE prewarm ladder.

``BLOCK_SIZE`` is a Triton constexpr, so each rung is its own compilation and
only the first real chunked prefill used to reach the top of the ladder. These
tests pin the ladder's shape (grid, rungs, skip-the-real-rung, keying) on CPU
and the "no residue" claim on CUDA.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash import speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _DFLASH_PREPARE_PREWARMED,
    prepare_dflash_inputs,
)


class _Recorder:
    """Stands in for the JIT'd Triton kernel; records every launch."""

    def __init__(self):
        self.launches: list[tuple[tuple[int, ...], int]] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((tuple(grid), kwargs["BLOCK_SIZE"]))

        return launch

    def warmed(self) -> list[tuple[tuple[int, ...], int]]:
        # The real launch is always last; a warmed launch may also fit in one
        # block when the real rung is the smallest, so count positions.
        return self.launches[:-1]

    def real(self) -> list[tuple[tuple[int, ...], int]]:
        return self.launches[-1:]


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(speculator, "_prepare_dflash_inputs_kernel", rec)
    _DFLASH_PREPARE_PREWARMED.clear()
    monkeypatch.delenv("VLLM_DFLASH_PREWARM", raising=False)
    yield rec
    _DFLASH_PREPARE_PREWARMED.clear()


def _call(
    *,
    num_reqs=2,
    max_scheduled=2047,
    num_query_per_req=8,
    block_table_width=8,
    device="cpu",
):
    d = torch.device(device)
    input_buffers = SimpleNamespace(
        input_ids=torch.zeros(8, dtype=torch.int32, device=d),
        positions=torch.zeros(8, dtype=torch.int64, device=d),
        query_start_loc=torch.zeros(3, dtype=torch.int32, device=d),
        seq_lens=torch.zeros(2, dtype=torch.int32, device=d),
    )
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_scheduled_tokens=np.full(num_reqs, max_scheduled, dtype=np.int32),
        positions=torch.zeros(8, dtype=torch.int64, device=d),
        query_start_loc=torch.zeros(3, dtype=torch.int32, device=d),
        idx_mapping=torch.zeros(num_reqs, dtype=torch.int32, device=d),
    )
    scalar_i64 = torch.zeros(8, dtype=torch.int64, device=d)
    prepare_dflash_inputs(
        input_buffers,
        torch.zeros(8, dtype=torch.int64, device=d),  # query_slot_mapping
        torch.zeros(8, dtype=torch.int64, device=d),  # context_positions
        torch.zeros(8, dtype=torch.int64, device=d),  # context_slot_mapping
        scalar_i64,  # sample_indices
        scalar_i64,  # sample_pos
        scalar_i64,  # sample_idx_mapping
        torch.zeros(4, dtype=torch.float32, device=d),
        scalar_i64,
        input_batch,
        torch.zeros(num_reqs, dtype=torch.int32, device=d),  # num_sampled
        torch.zeros(num_reqs, dtype=torch.int32, device=d),  # num_rejected
        scalar_i64,  # last_sampled
        scalar_i64,  # next_prefill_tokens
        torch.zeros(4, dtype=torch.float32, device=d),
        scalar_i64,
        torch.zeros((num_reqs, block_table_width), dtype=torch.int32, device=d),
        16,  # block_size
        0,  # cp_rank
        1,  # cp_size
        1,  # cp_interleave
        123,  # parallel_drafting_token_id
        num_query_per_req,
        7,  # num_speculative_steps
        4,  # max_num_reqs
        16,  # max_num_tokens
        32768,  # max_model_len
        sample_from_anchor=True,
    )


def test_ladder_warms_every_reachable_rung_once(recorder):
    # 2047 scheduled + 8 query = 2055 -> BLOCK_SIZE 256 (the real launch), so
    # the ladder starts at next_pow2(9) = 16 and warms 16/32/64/128.
    _call()

    assert recorder.warmed() == [
        ((2, 1), 16),
        ((2, 1), 32),
        ((2, 1), 64),
        ((2, 1), 128),
    ]
    # num_reqs rows, cdiv(2055, 256) = 9 blocks per row.
    assert recorder.real() == [((2, 9), 256)]
    assert len(_DFLASH_PREPARE_PREWARMED) == 4


def test_a_second_call_only_runs_the_real_launch(recorder):
    _call()
    recorder.launches.clear()

    _call()

    assert recorder.warmed() == []
    assert recorder.real() == [((2, 9), 256)]


def test_partial_completion_of_the_ladder_resumes_where_it_stopped(recorder):
    # A rung compiled by an earlier call is never launched again, and a later
    # call with a smaller real rung still warms only what is missing.
    _call(max_scheduled=200)  # 208 -> BLOCK_SIZE 256, same ladder
    recorder.launches.clear()
    _call(block_table_width=8)  # same key

    assert recorder.warmed() == []


def test_kill_switch_disables_the_ladder(recorder, monkeypatch):
    monkeypatch.setenv("VLLM_DFLASH_PREWARM", "0")
    _call()

    assert recorder.warmed() == []
    assert recorder.real() == [((2, 9), 256)]


def test_block_table_stride_is_part_of_the_key(recorder):
    # The draft KV group's block table shape changes the specialization.
    _call(block_table_width=8)
    recorder.launches.clear()
    _call(block_table_width=4)

    assert recorder.warmed() == [
        ((2, 1), 16),
        ((2, 1), 32),
        ((2, 1), 64),
        ((2, 1), 128),
    ]
    assert len(_DFLASH_PREPARE_PREWARMED) == 8


def test_a_small_real_rung_is_itself_warmed_on_the_ladder(recorder):
    # 4 scheduled + 8 query = 12 -> next_pow2 = 16; the real launch *is* the
    # first ladder rung, so it is launched once, not twice.
    _call(max_scheduled=4)

    assert recorder.real() == [((2, 1), 16)]
    assert recorder.warmed() == [
        ((2, 1), 32),
        ((2, 1), 64),
        ((2, 1), 128),
        ((2, 1), 256),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_warm_launches_leave_no_residue_in_the_outputs(monkeypatch):
    """The real launch rewrites every row a warm launch touched."""
    from tests.v1.spec_decode.test_dflash_prepare_inputs import _run_prepare

    monkeypatch.setenv("VLLM_DFLASH_PREWARM", "0")
    _DFLASH_PREPARE_PREWARMED.clear()
    reference = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
    )

    monkeypatch.delenv("VLLM_DFLASH_PREWARM")
    _DFLASH_PREPARE_PREWARMED.clear()
    warmed = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
    )
    assert _DFLASH_PREPARE_PREWARMED, "the ladder must have armed"

    def flat(ns, path):
        value = ns
        for attr in path:
            value = getattr(value, attr)
        return value.flatten()

    for path in (
        ("input_buffers", "input_ids"),
        ("input_buffers", "positions"),
        ("query_slot_mapping",),
        ("context_positions",),
        ("context_slot_mapping",),
        ("sample_indices",),
        ("sample_pos",),
        ("sample_idx_mapping",),
        ("temperature",),
        ("seeds",),
    ):
        torch.testing.assert_close(
            flat(warmed, path), flat(reference, path), rtol=0, atol=0
        )
