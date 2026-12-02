# Sparse CP exchange and state reuse on Ascend

This change adds opt-in document-routed exchange, checkpoint entry reuse, and received-transition caching for KDA/GDN on Triton-Ascend. Default AllGather and local attention arithmetic remain unchanged. New options fail explicitly when dispatch is disabled or the selected backend cannot handle them; CPU metadata planning remains supported.

## Numerical and sequence contract

For one document window, key-first state propagation is:

```text
H_out = S + M @ H_in
D_in  = G + N @ D_out
```

S/G have shape `[HV,K,V]`, and M/N have shape `[HV,K,K]`. Existing summaries pack `[state | transition]`. The backend owns preparation, scaling, precision, and local backward; exchange preserves chronological source order. Value-first storage changes orientation, not map order.

For the same window, N equals Mᵀ in real arithmetic; independently evaluated floating-point chains can differ. A packed rank's forward tail and backward head may belong to different documents, so transition reuse needs the reset contract below and numerical validation.

The new options support eager contiguous packed inputs: one physical batch, equal token partitions, and arbitrary document lengths. They reject zigzag and graph replay. Public initial/final states and dense B>1 remain outside the CP entry contract.

## Execution and ownership

```mermaid
flowchart TD
    I[Local tokens and document metadata] --> P[Backend preparation]
    P --> S[Forward S/M or backward G/N]
    S --> E{Summary exchange}
    E --> AG[AllGather]
    E --> AV[Document-routed AllToAllV]
    AG --> M[Ordered merge]
    AV --> M
    M --> H[Actual H_in or D_out]
    H --> L[Local attention or backward]
    AG --> C[Optional per-call M cache]
    C --> B[G-only backward and separate-input merge]
```

`FLACPContext` contains metadata, never a shared activation-cache slot. Autograd calls own saved transitions; checkpoint scopes own entries retained across replay. State P2P, RD, Ulysses, head scheduling, and automatic protocol selection are outside this change.

## Sparse AllToAllV

Set `summary_exchange="alltoallv"` in `build_cp_context`. Global CPU document boundaries define an immutable send/receive plan without per-document process groups. Forward sends a tail summary to ranks whose head continues the document; backward transposes these edges for head G/N. Compact receives retain source order for the existing merge.

All ranks enter an active collective, including zero-split participants. Only a globally disconnected plan skips exchange. Both device offsets and their CPU mirror must remain immutable. The path transports complete S/M or G/N; it does not prune endpoint transition production or change zero-state merge arithmetic.

For summary size Q, receiving uses `nrecv*Q` instead of `P*Q`, but sending may allocate and copy `nsend*Q`. Long documents can favor AllGather. Logical bytes do not predict physical link traffic, latency, or allocator peaks.

## Checkpoint entry reuse

Pass `cp_recompute_context_fn` itself as `checkpoint(..., use_reentrant=False, context_fn=...)`, consistently on all ranks. Forward snapshots only the actual first local document's H0. Replay rebuilds local Prepare/attention but skips forward summary production, exchange, and merge; real backward, convolution halo, and unrelated collectives still execute.

Each checkpoint invocation owns its entries. Replay checks call order and context identity/version; derived operator offsets may be recreated with the same layout. It does not detect arbitrary input mutation or swaps between identically described calls. Multiple in-flight regions and reverse backward are supported. Entries clear on replay exit, including early-stop/errors, or graph disposal. Nested scopes, compile/capture, and a second retained-graph replay are unsupported; never reuse the factory's returned pair.

H96/K=V128 requires 6 MiB per retained FP32 entry. Cost is independent of local token length and CP size, but accumulates across live layers/microbatches and need not reduce a single-layer peak.

## Received-transition caching

Set `cache_transitions=True` in `build_cp_context` for eager contiguous AllGather or sparse AllToAllV; default is `False`. Save compact copies of the relevant successor maps, release gathered S, then generate only G in backward. AllGather already receives every M; sparse forward routes successor M back to its predecessors in the same collective that exchanges S/M. The Ascend merge reads separate G and cached M inputs directly:

```text
D = 0
for j in reversed(relevant_successors):
    D = transpose(M[j]) @ D + G[j]
```

Interior successors belong to the continuing document. Only the final successor may have different head/tail documents; it is merged first with D=0, so its M has no effect. This assumes finite maps and no nonzero public terminal-state gradient. Saved maps are original local transitions, not a global product. Replacing independently generated N with Mᵀ still requires reference-gradient checks.

For K=V, AllGather backward logical input halves with unchanged forward, giving 25% fewer logical bytes over the pair. Sparse caching moves M traffic to forward: per dependency edge, 12+12 MiB becomes 18+6 MiB at H96/K128; total bytes do not decrease. Runtime savings also depend on skipped N production and cache extraction. Persistent storage is at most `4*HV*K*K*(L_max-1)` bytes per call, where L_max is maximum document rank span; worst case is O(P). Full forward AllGather still uses O(P) temporary storage. Measure absolute allocated/reserved peaks and multiple live calls.

Autograd saves M per invocation. Entry-cache scopes also retain these read-only maps across replay so backward receives the same policy. Ordinary saved transitions follow autograd's `retain_graph` lifetime. Sparse receives place predecessor S/M before successor M in source order. Release the outgoing pack before compacting retained M; retain only the compact copy for backward. All ranks use the same cache policy; a rank cannot independently change G-only to G/N.

## Qualification

Validate outputs and supported gradients against independent references without changing tolerances. Cover long/reset/disconnected documents, zero participants, state layouts, grouped heads, and multiple in-flight/replayed calls. Compare complete core forward/backward and absolute allocated/reserved memory, including cache copies. Local results cover Triton-Ascend/HCCL; generic GPU support for new options is deferred, and shared default-path changes still need GPU regression coverage.
