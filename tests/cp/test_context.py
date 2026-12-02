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
from fla.ops.cp.context import build_cp_context, get_cp_cu_seqlens
from fla.ops.cp.recompute import _cache_cp_entry, cp_recompute_context_fn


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
        pytest.param([0, 1, 7, 14, 20], 5, id='multiple-short-sequences'),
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
    active = any(any(row) for row in edges)
    calls = []
    for rank in range(world_size):
        ctx = get_cp_cu_seqlens(
            cu_seqlens=torch.tensor(offsets),
            world_size=world_size,
            rank=rank,
            group=object(),
            summary_exchange='alltoallv',
        )
        plan = ctx.summary_exchange_plan
        assert plan.send_counts == tuple(edges[rank])
        assert plan.recv_counts == tuple(row[rank] for row in edges)
        assert plan.active == active
        assert ctx.copy_for_backward().summary_exchange_plan is plan
        for forward in (True, False):
            sends = edges[rank] if forward else [row[rank] for row in edges]
            receives = [row[rank] for row in edges] if forward else edges[rank]
            sources = [peer for peer, count in enumerate(receives) if count]

            def exchange(output, input, output_split_sizes, input_split_sizes, group):
                assert input_split_sizes == sends
                assert output_split_sizes == receives
                assert group is ctx.group
                assert input.shape[0] == sum(sends)
                assert torch.equal(input, summaries[rank].expand(sum(sends), -1, -1, -1))
                output.copy_(summaries[sources])
                calls.append((rank, forward))

            monkeypatch.setattr(comm.dist, 'all_to_all_single', exchange)
            received, merge_rank = comm.exchange_cp_summaries(inp=summaries[rank], context=ctx, forward=forward)
            assert torch.equal(received, summaries[sources])
            actual = torch.zeros(2, 3, 2, dtype=torch.float64)
            expected = torch.zeros_like(actual)
            count = len(sources)
            for step, source in enumerate(sources if forward else sources[::-1]):
                index = merge_rank - count + step if forward else merge_rank + count - step
                actual = received[index, ..., 2:] @ actual + received[index, ..., :2]
                expected = summaries[source, ..., 2:] @ expected + summaries[source, ..., :2]
            assert torch.equal(actual, expected)
    assert len(calls) == (2 * world_size if active else 0)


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
def test_sparse_summary_exchange_with_transitions(offsets, world_size, monkeypatch):
    torch.manual_seed(42)
    summaries = torch.randn(world_size, 2, 3, 5, dtype=torch.float64)
    matrices = summaries[..., 2:]
    calls = []
    for rank in range(world_size):
        ctx = get_cp_cu_seqlens(
            cu_seqlens=torch.tensor(offsets), world_size=world_size, rank=rank, group=object(),
            summary_exchange='alltoallv', cache_transitions=True,
        )
        plan = ctx.summary_exchange_plan
        predecessors = list(range(rank - ctx.pre_num_ranks, rank))
        successors = list(range(rank + 1, rank + 1 + ctx.post_num_ranks))
        sm_size, m_size = summaries[rank].numel(), matrices[rank].numel()
        sends = [sm_size if peer in successors else m_size if peer in predecessors else 0 for peer in range(world_size)]
        receives = [sm_size if peer in predecessors else m_size if peer in successors else 0 for peer in range(world_size)]

        def exchange(output, input, output_split_sizes, input_split_sizes, group):
            assert input_split_sizes == sends and output_split_sizes == receives
            assert group is ctx.group
            assert input.ndim == output.ndim == 1
            sent = [matrices[rank].reshape(-1)] * len(predecessors) + [summaries[rank].reshape(-1)] * len(successors)
            expected = torch.cat(sent) if sent else summaries.new_empty(0)
            assert torch.equal(input, expected)
            incoming = [summaries[peer].reshape(-1) for peer in predecessors]
            incoming += [matrices[peer].reshape(-1) for peer in successors]
            output.copy_(torch.cat(incoming) if incoming else summaries.new_empty(0))
            calls.append(rank)

        monkeypatch.setattr(comm.dist, 'all_to_all_single', exchange)
        received, merge_rank, transitions = comm.exchange_cp_summaries_with_transitions(inp=summaries[rank], context=ctx)
        assert merge_rank == len(predecessors)
        assert torch.equal(received, summaries[predecessors])
        assert torch.equal(transitions, matrices[successors])
        assert transitions.is_contiguous()
        assert transitions.untyped_storage().nbytes() == transitions.numel() * transitions.element_size()
        received.fill_(float('nan'))
        assert torch.isfinite(transitions).all()
        assert ctx.copy_for_backward().cache_transitions
    assert len(calls) == (world_size if plan.active else 0)


@pytest.mark.parametrize(
    ('layout', 'summary_exchange'),
    [
        pytest.param('zigzag', 'alltoallv', id='sparse-zigzag'),
        pytest.param('contiguous', 'invalid', id='unknown-exchange'),
    ],
)
def test_sparse_summary_exchange_invalid(layout, summary_exchange):
    with pytest.raises(ValueError, match='summary|Sparse'):
        get_cp_cu_seqlens(
            cu_seqlens=torch.tensor([0, 16]),
            world_size=4,
            rank=0,
            layout=layout,
            summary_exchange=summary_exchange,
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
                k=x, w=x, u=x, context=ctx, cu_seqlens=ctx.cu_seqlens, return_transitions=ctx.cache_transitions,
            )
            entry = result[0] if ctx.cache_transitions else result
            if ctx.cache_transitions:
                x = x + result[1].sum()
            # Local consumers may modify their entry without altering the snapshot.
            entry.add_(1)
            x = (x + entry.sum()).sin()
        completions.append(True)
        return x

    def snapshots():
        return [weakref.ref(item[1]) for scope in scopes if scope() is not None for item in scope().entries]

    return SimpleNamespace(
        contexts=contexts, calls=calls, scopes=scopes, completions=completions,
        context_fn=context_fn, region=region, prepare=prepare, snapshots=snapshots,
    )


@pytest.mark.parametrize(
    ('early_stop', 'cache_transitions'),
    [(False, False), (True, False), (True, True)],
    ids=['complete-replay', 'early-stop', 'early-stop-with-transitions'],
)
def test_cp_recompute_checkpoint_matches(cp_checkpoint_case, early_stop, cache_transitions):
    case = cp_checkpoint_case
    for ctx in case.contexts:
        ctx.cache_transitions = cache_transitions
    x = torch.linspace(-.3, .3, 8, dtype=torch.float64).reshape(1, 4, 1, 2).requires_grad_()
    reference_x = x.detach().clone().requires_grad_()
    with set_checkpoint_early_stop(early_stop):
        reference = checkpoint(case.region, reference_x, use_reentrant=False)
    reference.sum().backward()
    assert len(case.calls) == 4
    case.calls.clear()
    case.completions.clear()
    with set_checkpoint_early_stop(early_stop):
        output = checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn)
    saved = case.snapshots()
    assert len(saved) == 2
    assert all(ref().shape == (1, 1, 2, 2) for ref in saved)
    output.sum().backward()
    assert torch.equal(output, reference) and torch.equal(x.grad, reference_x.grad)
    assert len(case.calls) == 2
    assert len(case.completions) == (1 if early_stop else 2)
    assert all(ref() is None for ref in saved)


def test_cp_recompute_derived_offsets(cp_checkpoint_case):
    case = cp_checkpoint_case
    offsets = []

    def region(x):
        cu_seqlens = case.contexts[0].cu_seqlens * 2
        offsets.append(cu_seqlens)
        entry = case.prepare(k=x, w=x, u=x, context=case.contexts[0], cu_seqlens=cu_seqlens)
        return (x + entry.sum()).sin()

    x = torch.ones(1, 4, 1, 2, dtype=torch.float64, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    checkpoint(region, ref_x, use_reentrant=False).sum().backward()
    output = checkpoint(region, x, use_reentrant=False, context_fn=case.context_fn)
    output.sum().backward()
    assert torch.equal(x.grad, ref_x.grad)
    assert len(offsets) == 4 and len({id(value) for value in offsets}) == 4


def test_cp_recompute_early_stop_unused_state(cp_checkpoint_case):
    case = cp_checkpoint_case

    def region(x):
        entry = case.prepare(k=x, w=x, u=x, context=case.contexts[0])
        result = (x + entry.sum()).sin()
        case.prepare(k=x, w=x, u=x, context=case.contexts[1])
        return result

    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    output = checkpoint(region, x, use_reentrant=False, context_fn=case.context_fn)
    saved = case.snapshots()
    assert len(saved) == 2
    replay_scope = case.scopes[-1]()
    output.sum().backward()
    assert replay_scope.position == 1
    assert len(case.calls) == 2 and all(ref() is None for ref in saved)


@pytest.mark.parametrize('cache_transitions', [False, True])
def test_cp_recompute_reverse_backward_and_discard(cp_checkpoint_case, cache_transitions):
    case = cp_checkpoint_case
    for ctx in case.contexts:
        ctx.cache_transitions = cache_transitions
    inputs = [torch.full((1, 4, 1, 2), value, dtype=torch.float64, requires_grad=True) for value in (.1, .2)]
    references = [x.detach().clone().requires_grad_() for x in inputs]
    for x in references:
        case.region(x).sum().backward()
    case.calls.clear()
    outputs = [checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn) for x in inputs]
    saved = case.snapshots()
    transitions = [
        weakref.ref(item[3]) for scope in case.scopes if scope() is not None
        for item in scope().entries if item[3] is not None
    ]
    assert len(transitions) == (4 if cache_transitions else 0)
    assert len(saved) == 4
    outputs[1].sum().backward()
    assert all(ref() is not None for ref in saved[:2])
    assert all(ref() is None for ref in saved[2:])
    outputs[0].sum().backward()
    assert all(torch.equal(x.grad, reference.grad) for x, reference in zip(inputs, references))
    assert len(case.calls) == 4 and all(ref() is None for ref in saved + transitions)
    unused = checkpoint(case.region, inputs[0], use_reentrant=False, context_fn=case.context_fn)
    discarded = case.snapshots()
    assert len(discarded) == 2
    del unused
    gc.collect()
    assert all(ref() is None for ref in discarded)


@pytest.mark.parametrize('phase', ['forward', 'replay'])
def test_cp_recompute_exception_releases_entries(cp_checkpoint_case, phase):
    case = cp_checkpoint_case
    fail = phase == 'forward'
    saved = []

    def region(x):
        result = case.region(x)
        if fail:
            saved.extend(case.snapshots())
            raise RuntimeError('test failure after state preparation')
        return result

    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    with pytest.raises(RuntimeError, match='test failure'):
        with set_checkpoint_early_stop(False):
            output = checkpoint(region, x, use_reentrant=False, context_fn=case.context_fn)
        fail = True
        output.sum().backward()
    assert len(saved) == 2 and all(ref() is None for ref in saved)
    # A failed replay must not leave a context active for the next invocation.
    checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn).sum().backward()


def test_cp_recompute_metadata_mutation(cp_checkpoint_case):
    case = cp_checkpoint_case
    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    output = checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn)
    saved = case.snapshots()
    case.contexts[0].cu_seqlens.add_(0)
    with pytest.raises(RuntimeError, match='context metadata'):
        output.sum().backward()
    assert all(ref() is None for ref in saved)


def test_cp_recompute_repeated_and_nested_replay(cp_checkpoint_case):
    case = cp_checkpoint_case
    x = torch.ones(1, 4, 1, 2, requires_grad=True)
    output = checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn)
    output.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError, match='one replay'):
        output.sum().backward()

    def nested(x):
        x = case.region(x)
        return checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn)

    with pytest.raises(RuntimeError, match='Nested CP'):
        checkpoint(nested, x, use_reentrant=False, context_fn=case.context_fn)
    checkpoint(case.region, x, use_reentrant=False, context_fn=case.context_fn).sum().backward()


def test_transition_cache_requires_contiguous():
    with pytest.raises(ValueError, match='transition caching'):
        get_cp_cu_seqlens(
            torch.tensor([0, 16]), world_size=4, rank=0,
            layout='zigzag', cache_transitions=True,
        )


@pytest.mark.parametrize(
    ('route', 'option'),
    [
        pytest.param('unavailable', 'sparse', id='missing-backend-sparse'),
        pytest.param('disabled', 'entry_replay', id='disabled-backend-replay'),
        pytest.param('rejected', 'cache_flag', id='rejected-backend-cache'),
        pytest.param('unavailable', 'return_transitions', id='missing-backend-forward-m'),
        pytest.param('disabled', 'cached_transitions', id='disabled-backend-backward-m'),
    ],
)
def test_summary_options_reject_generic_fallback(route, option, monkeypatch):
    backend = backends.BaseBackend()
    monkeypatch.setattr(backend, 'is_available', lambda: route != 'unavailable')
    monkeypatch.setattr(backend, 'is_enabled', lambda: route != 'disabled')
    monkeypatch.setattr(backend, 'verify', lambda *args, **kwargs: (route != 'rejected', 'test verifier rejection'))
    backend.implementation = lambda *args, **kwargs: None
    registry = backends._get_operation_registry('cp')
    monkeypatch.setattr(registry, '_backends', {'test': backend})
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


def test_default_preprocess_preserves_no_cp_calls(monkeypatch):
    registry = backends._get_operation_registry('cp')
    monkeypatch.setattr(registry, '_backends', {})
    tensor = torch.zeros(1)
    assert chunk_delta_h.chunk_gated_delta_rule_fwd_h_pre_process(k=tensor, w=tensor, u=tensor, initial_state=tensor) is tensor
    result = chunk_delta_h.chunk_gated_delta_rule_bwd_dhu_pre_process(
        q=tensor, k=tensor, w=tensor, do=tensor, dv=tensor, dht=tensor, initial_state=tensor,
    )
    assert result[0] is tensor and result[1] is tensor


def test_summary_options_reject_globally_disabled_dispatch(run_python):
    run_python(
        """
        import torch
        from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process

        tensor = torch.zeros(1)
        try:
            chunk_gated_delta_rule_fwd_h_pre_process(k=tensor, w=tensor, u=tensor, return_transitions=True)
        except NotImplementedError as error:
            assert 'enabled Triton-Ascend CP backend' in str(error)
        else:
            raise AssertionError('disabled dispatch silently accepted CP transition caching')
        """,
        FLA_DISABLE_BACKEND_DISPATCH='1',
    )
