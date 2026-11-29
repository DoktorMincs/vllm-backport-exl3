# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.8-27B + DFlash2: only the drafter's group may lose its tail block.

The deployed geometry is 1648-token blocks for the 16 full-attention and 48
Mamba target layers and 64-token blocks for the drafter's 5 sliding-window
layers, so the prefix-cache hit alignment is lcm(1648, 64) = 6592 and the
scheduler clips prefill chunks to 1648 while ``max_num_scheduled_tokens`` caps
them at 2048. With no group annotated every consumer flags all of them, the
full-attention groups drop their trailing block and their hit floors to the
previous 6592 boundary -- at a 7-8k prompt there is none, so reuse is zero.

These tests drive the real ``Scheduler._mamba_block_aligned_split`` and the
real ``KVCacheManager``; nothing here asserts against a hand-made hit.
"""

import types

import pytest
import torch

from tests.v1.core.prefix_cache.test_mamba_eagle_resume_checkpoint import (
    PREFIX,
    _stub,
)
from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)

BLOCK_SIZE = 1648  # target full attention + mamba
SW_BLOCK_SIZE = 64  # drafter sliding window
HASH_BLOCK_SIZE = 16
MAX_NUM_SCHEDULED_TOKENS = 2048

DRAFT_LAYERS = [f"model.layers.{64 + i}.self_attn.attn" for i in range(5)]


def _config(*, flag_draft_group: bool) -> KVCacheConfig:
    common = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    full = FullAttentionSpec(block_size=BLOCK_SIZE, **common)
    mamba = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=7,
    )
    sliding = SlidingWindowSpec(
        block_size=SW_BLOCK_SIZE,
        sliding_window=2048,
        extra_retained_tokens=BLOCK_SIZE,
        **common,
    )
    groups = [KVCacheGroupSpec([f"model.layers.{i}.attn"], full) for i in range(2)]
    groups += [
        KVCacheGroupSpec([f"model.layers.{2 + i}.attn"], mamba) for i in range(6)
    ]
    groups.append(KVCacheGroupSpec(list(DRAFT_LAYERS), sliding))
    if flag_draft_group:
        groups[-1] = KVCacheGroupSpec(list(DRAFT_LAYERS), sliding, is_eagle_group=True)
    return KVCacheConfig(num_blocks=4096, kv_cache_tensors=[], kv_cache_groups=groups)


def _manager(*, flag_draft_group: bool):
    init_none_hash(sha256)
    return make_kv_cache_manager(
        kv_cache_config=_config(flag_draft_group=flag_draft_group),
        max_model_len=1 << 20,
        enable_caching=True,
        hash_block_size=HASH_BLOCK_SIZE,
        use_eagle=True,
        enable_mamba_fine_grained_prefix_cache=False,
    )


def _prefill(manager, stub, request):
    """``Scheduler.schedule``'s two steps: cap the chunk, then let Mamba split it."""
    blocks, local, junction = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    first = True
    while request.num_computed_tokens < request.num_tokens:
        new_local = local if first else 0
        start = request.num_computed_tokens + new_local
        if start >= request.num_tokens:
            break
        num_new = min(MAX_NUM_SCHEDULED_TOKENS, request.num_tokens - start)
        num_new = Scheduler._mamba_block_aligned_split(
            stub, request, num_new, new_local, 0
        )
        if num_new <= 0:
            break
        assert (
            manager.allocate_slots(
                request,
                num_new,
                num_new_computed_tokens=new_local,
                new_computed_blocks=blocks if first else None,
                has_scheduled_reqs=False,
            )
            is not None
        )
        request.num_computed_tokens = start + num_new
        _, retained = manager.take_kv_cache_block_copies()
        if retained:
            manager.block_pool.free_blocks(retained)
        manager.new_step_starts()
        first = False


def _sibling_hit(*, flag_draft_group: bool, prompt_len: int) -> int:
    manager = _manager(flag_draft_group=flag_draft_group)
    stub = _stub(manager, BLOCK_SIZE, HASH_BLOCK_SIZE)
    stub.cache_config = types.SimpleNamespace(block_size=BLOCK_SIZE)
    stub.max_num_scheduled_tokens = MAX_NUM_SCHEDULED_TOKENS

    owner = make_request(
        "owner", PREFIX[:prompt_len] + [-1] * 32, HASH_BLOCK_SIZE, sha256
    )
    _prefill(manager, stub, owner)

    sibling = make_request(
        "sibling", PREFIX[:prompt_len] + [-2] * 32, HASH_BLOCK_SIZE, sha256
    )
    return manager.get_computed_blocks(sibling)[1]


def test_without_the_flag_the_full_attention_groups_zero_reuse():
    # Pinned as the reason the annotation exists: at 8k the full-attention
    # groups drop their 6592-block and have no earlier aligned hit.
    assert _sibling_hit(flag_draft_group=False, prompt_len=8000) == 0


@pytest.mark.parametrize("prompt_len", [7000, 8000, 14000])
def test_flagging_the_drafters_group_restores_the_aligned_hit(prompt_len):
    # 6592 is the first aligned boundary under the prompt; at 14k the second
    # one (13184) is reachable too, but MIN over groups is what matters, so
    # the negotiated hit is still 6592 only if some group stops there.
    hit = _sibling_hit(flag_draft_group=True, prompt_len=prompt_len)
    assert hit >= 6592, f"prompt {prompt_len}: expected reuse at 6592, got {hit}"


def test_annotation_never_flags_a_mamba_group():
    # The guard the coordinator pins: on this geometry the single annotated
    # group must be the sliding-window one.
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SlidingWindowManager,
    )

    manager = _manager(flag_draft_group=True)
    annotated = manager.coordinator.eagle_group_ids
    assert len(annotated) == 1
    (flagged_manager,) = [
        m
        for m in manager.coordinator.single_type_managers
        if m.kv_cache_group_id in annotated
    ]
    assert isinstance(flagged_manager, SlidingWindowManager)
    assert not isinstance(flagged_manager, MambaManager)
