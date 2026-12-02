# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Invocation-local CP entry reuse for non-reentrant activation checkpointing."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from inspect import signature

import torch

_ACTIVE_REPLAY = ContextVar("fla_cp_recompute", default=None)


class _CPReplayScope:
    def __init__(self, entries, *, replay):
        self.entries = entries
        self.replay = replay
        self.position = 0
        self.used = False
        self.token = None

    def __enter__(self):
        if self.used:
            raise RuntimeError("CP entry caching supports one replay per checkpoint; retained-graph replay is unsupported.")
        if _ACTIVE_REPLAY.get() is not None:
            raise RuntimeError("Nested CP entry-cache scopes are unsupported.")
        self.used = True
        self.token = _ACTIVE_REPLAY.set(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _ACTIVE_REPLAY.reset(self.token)
        self.token = None
        # Checkpoint early-stop is an exception. Always release the remaining entries,
        # without masking it or demanding execution of the unused forward suffix.
        incomplete = self.replay and exc_type is None and self.position != len(self.entries)
        if self.replay or exc_type is not None:
            self.entries.clear()
        if incomplete:
            raise RuntimeError("CP entry-cache replay executed fewer state calls than its original forward.")
        return False


def cp_recompute_context_fn():
    """Return isolated contexts for ``checkpoint(..., use_reentrant=False)``.

    Pass this function itself as ``context_fn``; do not reuse its returned pair.
    Every rank must enable it for the same checkpoint regions. The first forward
    snapshots the actual CP entry state and retains optional received transitions.
    Replay still prepares local tensors and computes local attention, but skips
    forward summary production and exchange.
    Replay preserves the selected backward policy, including optional transition
    caching; the real backward exchange still runs.

    Execution requires the Triton-Ascend CP backend. CPU metadata and simulated
    lifecycle checks do not require an accelerator. The initial contract is eager,
    contiguous packed CP with immutable context metadata and identical calls/inputs
    on replay. Nested checkpoints inside these
    regions, graph capture/compile, and repeated backward with retain_graph are
    unsupported. Cached states are released after replay (including early-stop
    or exceptions), or when an unused checkpoint graph is discarded.
    """
    if torch.compiler.is_compiling():
        raise NotImplementedError("CP entry caching does not support torch.compile or graph capture.")
    entries = []
    return _CPReplayScope(entries, replay=False), _CPReplayScope(entries, replay=True)


def _tensor_metadata(tensor, *, identity=False):
    if tensor is None:
        return None
    metadata = (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)
    if identity:
        metadata += (id(tensor), tensor._version)
    return metadata


def _entry_signature(arguments):
    context = arguments['context']
    if arguments['use_graph'] or context.layout != 'contiguous':
        raise NotImplementedError("CP entry caching requires eager contiguous CP.")
    if arguments['initial_state'] is not None:
        raise ValueError("CP entry caching does not accept a public initial_state.")
    # Metadata only: never read device offsets back or retain token activations.
    # Prepared tensors and derived offsets (e.g. GDP householder windows) are
    # recreated on replay. Check their layout, and the owning context's identity/version.
    tensors = tuple(_tensor_metadata(arguments[name]) for name in ('k', 'w', 'u', 'g', 'gk', 'bg', 'v'))
    context_metadata = (
        id(context), id(context.group), context.layout, context.summary_exchange, context.summary_exchange_plan,
        context.is_first_rank, context.is_last_rank, context.pre_num_ranks, context.post_num_ranks, context.cache_transitions,
        _tensor_metadata(context.cu_seqlens, identity=True),
        _tensor_metadata(context.cu_seqlens_cpu, identity=True),
    )
    return (context_metadata, tensors, _tensor_metadata(arguments['cu_seqlens']),
            arguments['chunk_size'], arguments['state_v_first'], arguments.get('return_transitions', False))


def _cache_cp_entry(function):
    """Intercept the backend preprocess before it produces any CP summaries."""
    call_signature = signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        scope = _ACTIVE_REPLAY.get()
        if scope is None:
            return function(*args, **kwargs)
        bound = call_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        context = bound.arguments['context']
        if context is None or context.group is None:
            return function(*args, **kwargs)
        key = _entry_signature(bound.arguments)
        if scope.replay:
            if scope.position >= len(scope.entries) or scope.entries[scope.position][0] != key:
                raise RuntimeError("CP entry-cache replay changed call order, layout, or context metadata.")
            _, saved, full_shape, transitions = scope.entries[scope.position]
            scope.position += 1
            # Return independent storage; local consumers must never mutate the cache.
            if full_shape[0] == 1:
                entry = saved.clone()
            else:
                entry = saved.new_zeros(full_shape)
                entry[:1].copy_(saved)
            return (entry, transitions) if bound.arguments.get('return_transitions', False) else entry
        result = function(*args, **kwargs)
        entry, transitions = result if bound.arguments.get('return_transitions', False) else (result, None)
        # Only the first local document can continue from the preceding rank.
        # Clone outside save_for_backward so checkpoint's saved-tensor hooks cannot
        # discard the snapshot or keep the complete per-document backing storage.
        scope.entries.append((
            key, entry[:1].detach().clone(), tuple(entry.shape),
            transitions.detach() if transitions is not None else None,
        ))
        return result

    return wrapped
