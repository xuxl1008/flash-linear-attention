# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from fla import backends
from fla.ops.cp import chunk_delta_h, comm, context
from fla.ops.cp.checkpoint_state_cache import _cache_cp_entry, cp_recompute_context_fn
from fla.ops.cp.context import build_cp_context, get_cp_cu_seqlens


@pytest.mark.parametrize(
    ('total_tokens', 'world_size'),
    [
        pytest.param(10, 3, id='remainder'),
        pytest.param(14, 4, id='remainder-varlen'),
    ],
)
def test_get_cp_cu_seqlens_invalid_total(total_tokens: int, world_size: int):
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=rf"`total_tokens` \({total_tokens}\) must be divisible by `world_size` \({world_size}\)",
    ):
        get_cp_cu_seqlens(cu_seqlens, world_size=world_size, rank=0)


def test_get_cp_cu_seqlens_empty_partition():
    total_tokens = 2
    world_size = 3
    cu_seqlens = torch.tensor([0, total_tokens], dtype=torch.long)

    with pytest.raises(
        ValueError,
        match=rf"`total_tokens` \({total_tokens}\) must be at least `world_size` \({world_size}\)",
    ):
        get_cp_cu_seqlens(cu_seqlens, world_size=world_size, rank=0)


def test_get_cp_cu_seqlens_varlen():
    context = get_cp_cu_seqlens(
        cu_seqlens=torch.tensor([0, 5, 12], dtype=torch.long),
        world_size=3,
        rank=1,
    )

    assert context.cu_seqlens_cpu.tolist() == [0, 1, 4]
    assert context.pre_num_conv_tokens == 4
    assert context.pre_num_ranks == 1
    assert not context.is_first_rank
    assert context.post_num_ranks == 1
    assert not context.is_last_rank


@pytest.mark.parametrize('use_tf32x3', [False, True])
def test_precision_keyword(use_tf32x3: bool, monkeypatch):
    monkeypatch.setattr(context.dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(context.dist, 'get_rank', lambda group: 0)
    kwargs = dict(cu_seqlens=torch.tensor([0, 256]), group=object(), use_tf32x3_affine_chain=use_tf32x3)
    if use_tf32x3:
        cp_context = build_cp_context(**kwargs)
        assert not hasattr(cp_context, 'use_tf32x3_affine_chain')
    else:
        with pytest.raises(ValueError, match='use_tf32x3_affine_chain=False'):
            build_cp_context(**kwargs)


@pytest.mark.parametrize(
    ('is_nvidia', 'is_npu', 'device_name', 'capability', 'supported'),
    [
        pytest.param(True, False, 'cuda:1', (7, 5), False, id='turing'),
        pytest.param(True, False, 'cuda:1', (8, 0), True, id='ampere'),
        pytest.param(False, False, 'cuda:1', (9, 0), False, id='amd'),
        pytest.param(False, False, 'cpu', (0, 0), False, id='cpu'),
        pytest.param(False, True, 'npu:1', None, True, id='ascend'),
    ],
)
def test_device_requirement(is_nvidia, is_npu, device_name, capability, supported, monkeypatch):
    monkeypatch.setattr(context, 'IS_NVIDIA', is_nvidia)
    monkeypatch.setattr(context, 'IS_NPU', is_npu)
    device = SimpleNamespace(type='npu', index=1) if is_npu else torch.device(device_name)
    checked_devices = []

    def get_capability(device_index):
        checked_devices.append(device_index)
        return capability

    monkeypatch.setattr(context, 'get_device_capability', get_capability)
    if supported:
        context._check_cp_device(device)
    else:
        with pytest.raises(RuntimeError, match='compute capability >= 8.0'):
            context._check_cp_device(device)
    assert checked_devices == ([1] if is_nvidia else [])


@pytest.mark.parametrize(
    ('offsets', 'world_size'),
    [
        pytest.param([0, 20], 5, id='single-sequence'),
        pytest.param([0, 9, 20], 4, id='head-tail-reset'),
        pytest.param([0, 4, 8, 12, 16], 4, id='all-disconnected'),
        pytest.param([0, 1, 7, 14, 28], 7, id='multiple-short-sequences'),
        pytest.param([0, 4, 12, 16], 4, id='zero-count-participants'),
    ],
)
def test_sparse_summary_exchange(offsets, world_size, monkeypatch):
    torch.manual_seed(42)
    length = offsets[-1] // world_size
    head_docs = [next(i for i, end in enumerate(offsets[1:]) if rank * length < end) for rank in range(world_size)]
    tail_docs = [next(i for i, end in enumerate(offsets[1:]) if (rank + 1) * length <= end) for rank in range(world_size)]
    edges = [[int(src < dst and tail_docs[src] == head_docs[dst]) for dst in range(world_size)]
             for src in range(world_size)]
    summaries = torch.randn(world_size, 2, 3, 5, dtype=torch.float64) * .1
    matrices = summaries[..., 2:]
    active = any(any(row) for row in edges)
    calls = []
    for rank in range(world_size):
        contexts = {
            mode: get_cp_cu_seqlens(
                cu_seqlens=torch.tensor(offsets),
                world_size=world_size,
                rank=rank,
                group=object(),
                summary_exchange=mode,
                cache_transitions=True,
            ) for mode in ('alltoallv', 'all_gather')
        }
        ctx = contexts['alltoallv']
        plan = ctx.summary_exchange_plan
        assert plan.send_counts == tuple(edges[rank])
        assert plan.recv_counts == tuple(row[rank] for row in edges)
        assert plan.active == active
        assert ctx.copy_for_backward().summary_exchange_plan is plan
        assert ctx.copy_for_backward().cache_transitions

        def gather(inp, group):
            assert group is ctx.group and torch.equal(inp, summaries[rank])
            calls.append((rank, 'all_gather'))
            return summaries.clone(), None

        monkeypatch.setattr(comm, 'all_gather_into_tensor', gather)
        monkeypatch.setattr(comm.dist, 'get_rank', lambda group: rank)
        for mode, forward, return_transitions in (
            ('alltoallv', True, False), ('alltoallv', False, False),
            ('alltoallv', True, True), ('all_gather', True, True),
        ):
            ctx = contexts[mode]
            sends = edges[rank] if forward else [row[rank] for row in edges]
            receives = [row[rank] for row in edges] if forward else edges[rank]
            sources = [peer for peer, count in enumerate(receives) if count]
            successors = [peer for peer, count in enumerate(sends) if count]
            sm_size, m_size = summaries[rank].numel(), matrices[rank].numel()
            send_sizes, recv_sizes = sends, receives
            if return_transitions:
                send_sizes = [post * sm_size + pre * m_size for post, pre in zip(sends, receives)]
                recv_sizes = [pre * sm_size + post * m_size for post, pre in zip(sends, receives)]
            sent = [summaries[rank] if send else matrices[rank] for send, recv in zip(sends, receives)
                    if send or (return_transitions and recv)]
            incoming = [summaries[peer] if recv else matrices[peer] for peer, recv in enumerate(receives)
                        if recv or (return_transitions and sends[peer])]

            def exchange(output, input, output_split_sizes, input_split_sizes, group):
                assert input_split_sizes == send_sizes
                assert output_split_sizes == recv_sizes
                assert group is ctx.group
                assert input.ndim == output.ndim == (1 if return_transitions else summaries.ndim)
                expected = torch.cat([item.flatten() for item in sent]) if sent else summaries.new_empty(0)
                assert torch.equal(input.flatten(), expected)
                received = torch.cat([item.flatten() for item in incoming]) if incoming else summaries.new_empty(0)
                output.copy_(received.view_as(output))
                calls.append((rank, forward, return_transitions))

            monkeypatch.setattr(comm.dist, 'all_to_all_single', exchange)
            received, merge_rank, transitions = comm.exchange_cp_summaries(
                inp=summaries[rank],
                context=ctx,
                forward=forward,
                return_transitions=return_transitions,
            )
            assert torch.equal(received, summaries if mode == 'all_gather' else summaries[sources])
            assert merge_rank == (rank if mode == 'all_gather' else len(sources) if forward else -1)
            if return_transitions:
                assert torch.equal(transitions, matrices[successors])
                assert transitions.is_contiguous()
                assert transitions.untyped_storage().nbytes() == transitions.numel() * transitions.element_size()
                received.fill_(float('nan'))
                assert torch.isfinite(transitions).all()
            else:
                assert transitions is None
    assert len(calls) == world_size * (4 if active else 1)


@pytest.mark.parametrize(
    ('layout', 'summary_exchange', 'cache_transitions', 'error'),
    [
        pytest.param('zigzag', 'alltoallv', False, 'Sparse', id='sparse-zigzag'),
        pytest.param('contiguous', 'invalid', False, 'summary', id='unknown-exchange'),
        pytest.param('zigzag', 'all_gather', True, 'transition caching', id='cached-zigzag'),
    ],
)
def test_summary_options_invalid(layout, summary_exchange, cache_transitions, error):
    with pytest.raises(ValueError, match=error):
        get_cp_cu_seqlens(
            torch.tensor([0, 16]), world_size=4, rank=0,
            layout=layout, summary_exchange=summary_exchange, cache_transitions=cache_transitions,
        )


@pytest.fixture
def cp_checkpoint_case():
    contexts = [get_cp_cu_seqlens(torch.tensor([0, 6, 7, 8]), world_size=2, rank=1, group=object()) for _ in range(2)]
    calls, scopes, completions = [], [], []

    @_cache_cp_entry
    def prepare(k, w, u, g=None, gk=None, bg=None, v=None, initial_state=None,
                cu_seqlens=None, chunk_size=64, state_v_first=False, use_graph=False, context=None, return_transitions=False):
        calls.append(context)
        entry = k.new_zeros((3, 1, 2, 2))
        entry[0] = k.detach().mean()
        if return_transitions:
            return entry, k.detach().mean().expand(1, 1, 2, 2).clone()
        return entry

    def context_fn():
        pair = cp_recompute_context_fn()
        scopes.append(weakref.ref(pair[1]))
        return pair

    def region(x):
        for ctx in contexts:
            result = prepare(
                k=x, w=x, u=x, context=ctx, cu_seqlens=ctx.cu_seqlens * 2, return_transitions=ctx.cache_transitions,
            )
            entry = result[0] if ctx.cache_transitions else result
            if ctx.cache_transitions:
                x = x + result[1].sum()
            # local consumers may modify their entry without altering the snapshot.
            entry.add_(1)
            x = (x + entry.sum()).sin()
        # early-stop replay must also release an unused forward suffix.
        prepare(k=x, w=x, u=x, context=contexts[-1], return_transitions=contexts[-1].cache_transitions)
        completions.append(True)
        return x

    def snapshots():
        return [weakref.ref(tensor) for scope in scopes if scope() is not None
                for item in scope().entries for tensor in (item[1], item[3]) if tensor is not None]

    return SimpleNamespace(
        contexts=contexts, calls=calls, scopes=scopes, completions=completions,
        context_fn=context_fn, region=region, snapshots=snapshots,
    )


@pytest.mark.parametrize(
    ('early_stop', 'cache_transitions'),
    [(False, False), (True, False), (True, True)],
    ids=['complete-replay', 'early-stop', 'early-stop-with-transitions'],
)
def test_cp_recompute_checkpoint_lifecycle(cp_checkpoint_case, early_stop, cache_transitions):
    case = cp_checkpoint_case
    for ctx in case.contexts:
        ctx.cache_transitions = cache_transitions
    inputs = [torch.full((1, 4, 1, 2), value, dtype=torch.float64, requires_grad=True) for value in (.1, .2)]
    references = [x.detach().clone().requires_grad_() for x in inputs]
    expected = [case.region(x) for x in references]
    for output in expected:
        output.sum().backward()
    case.calls.clear()
    case.completions.clear()
    with set_checkpoint_early_stop(early_stop):
        outputs = [checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn) for x in inputs]
    saved = case.snapshots()
    replay_scopes = [scope() for scope in case.scopes]
    per_checkpoint = 6 if cache_transitions else 3
    assert len(saved) == 2 * per_checkpoint
    assert all(ref().shape == (1, 1, 2, 2) for ref in saved)
    assert all(torch.equal(output, reference) for output, reference in zip(outputs, expected))
    outputs[1].sum().backward()
    assert all(ref() is not None for ref in saved[:per_checkpoint])
    assert all(ref() is None for ref in saved[per_checkpoint:])
    outputs[0].sum().backward()
    assert all(torch.equal(x.grad, reference.grad) for x, reference in zip(inputs, references))
    assert len(case.calls) == 6
    assert all(scope.position == (2 if early_stop else 3) for scope in replay_scopes)
    assert len(case.completions) == (2 if early_stop else 4)
    assert all(ref() is None for ref in saved)
    unused = checkpoint(case.region, inputs[0], use_reentrant=False, context_fn=case.context_fn)
    discarded = case.snapshots()
    assert len(discarded) == per_checkpoint
    del unused
    gc.collect()
    assert all(ref() is None for ref in discarded)


@pytest.mark.parametrize(
    ('failure', 'error'),
    [
        ('forward', 'test failure'),
        ('replay', 'test failure'),
        ('metadata', 'context metadata'),
        ('repeated', 'one replay'),
        ('nested', 'Nested CP'),
    ],
)
def test_cp_recompute_failure_releases_entries(cp_checkpoint_case, failure, error):
    case = cp_checkpoint_case
    for ctx in case.contexts:
        ctx.cache_transitions = True
    fail = failure == 'forward'
    saved = []

    def region(x):
        result = case.region(x)
        if not saved:
            saved.extend(case.snapshots())
        if fail:
            raise RuntimeError('test failure after state preparation')
        if failure == 'nested':
            return checkpoint(case.region, result, use_reentrant=False, context_fn=case.context_fn)
        return result

    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    with pytest.raises(RuntimeError, match=error), set_checkpoint_early_stop(False):
        output = checkpoint(region, x, use_reentrant=False, context_fn=case.context_fn)
        if failure == 'metadata':
            case.contexts[0].cu_seqlens.add_(0)
        elif failure == 'repeated':
            output.sum().backward(retain_graph=True)
        fail = failure == 'replay'
        output.sum().backward()
    assert len(saved) == 6 and all(ref() is None for ref in saved)
    checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn).sum().backward()


@pytest.mark.parametrize('option', ['sparse', 'entry_replay', 'cache_flag', 'return_transitions', 'cached_transitions'])
def test_summary_options_reject_generic_fallback(option, monkeypatch):
    registry = backends._get_operation_registry('cp')
    monkeypatch.setattr(registry, '_backends', {})
    ctx = get_cp_cu_seqlens(
        torch.tensor([0, 16]), world_size=2, rank=0, group=object(),
        summary_exchange='alltoallv' if option == 'sparse' else 'all_gather',
        cache_transitions=option == 'cache_flag',
    )
    tensor = torch.zeros(1)
    entry = chunk_delta_h.chunk_gated_delta_rule_fwd_h_pre_process
    arguments = dict(k=tensor, w=tensor, u=tensor, context=ctx)
    if option == 'return_transitions':
        arguments['return_transitions'] = True
    elif option == 'cached_transitions':
        entry = chunk_delta_h.chunk_gated_delta_rule_bwd_dhu_pre_process
        arguments = dict(q=tensor, k=tensor, w=tensor, do=tensor, dv=tensor, context=ctx, cached_transitions=tensor)
    scope = cp_recompute_context_fn()[0] if option == 'entry_replay' else nullcontext()
    with scope, pytest.raises(NotImplementedError, match='enabled Triton-Ascend CP backend'):
        entry(**arguments)


def test_summary_options_reject_globally_disabled_dispatch(run_python):
    run_python(
        """
        import pytest
        import torch
        from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process

        tensor = torch.zeros(1)
        with pytest.raises(NotImplementedError, match='enabled Triton-Ascend CP backend'):
            chunk_gated_delta_rule_fwd_h_pre_process(k=tensor, w=tensor, u=tensor, return_transitions=True)
        """,
        FLA_DISABLE_BACKEND_DISPATCH='1',
    )
