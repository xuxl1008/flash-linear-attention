# Sparse summary exchange and state reuse for linear attention

This change has two workstreams on Ascend: sparse summary exchange and checkpoint entry reuse; optional received forward transitions for KDA/Gated DeltaNet G-only backward AllGather or sparse AllToAllV. Existing local attention kernels and default AllGather behavior remain the reference.

## Status and scope

| Capability | Status in the published code | Purpose |
| --- | --- | --- |
| AllGather with ordered fused merge | Retained default | Existing state exchange |
| Contiguous TND AllToAllV | Ascend only, opt-in | Route summaries only to document consumers |
| Independent-window backward summaries | Deferred | Generic primitive remains unchanged |
| G-only backward summary | Ascend transition-cache path only | Omit backward transition programs |
| Actual entry H0 reuse during checkpoint replay | Ascend only, opt-in | Avoid replaying forward summary production and exchange |
| Cached forward transitions plus G-only backward | Ascend only, opt-in for KDA/GDN | Avoid regenerating N and exchanging it in backward AllGather |

Generic sparse execution, H0 replay, G-only backward, and separate-M merge are deferred. Generic defaults retain the existing full-summary AllGather path. The default preprocess rejects new options when dispatch is disabled, the Ascend backend is unavailable, or its verifier rejects the call. CPU metadata construction and simulated cache lifecycle remain device independent.

State P2P, recursive doubling, Ulysses, head scheduling, grouped protocols, and an automatic planner are separate follow-ups, outside this PR. This PR does not expose them as callable options.

## Numerical and sequence contract

For one local document window, use key-first notation:

~~~text
H_out = S + M @ H_in
D_in  = G + N @ D_out
~~~

S/G have shape [HV, K, V], and M/N have shape [HV, K, K]. Existing summary storage is [state | transition], with shape [HV, K, V+K]. Value-first state storage changes orientation, not the chronological order of the maps.

The backend owns preparation, summary arithmetic, gate scaling, precision, and local backward. The exchange owns the ordered consumer relation and the lifetime of its buffers. The current default produces N independently; the Ascend transition-cache path does not change that default.

For the same window, N equals the transpose of M in real arithmetic. Finite-precision forward and reverse chains can differ. In TND, a rank's forward tail and backward head can also belong to different documents. Reuse therefore needs a window/reset contract and independent-reference validation, rather than a transport silently substituting M.T.

The implemented sparse high-level path uses one physical batch of contiguous packed tokens and equal token partitions across ranks. Document lengths may be unequal and need not be chunk aligned. Dense B>1 at the high-level CP entry remains unsupported. Zigzag and graph replay are rejected for the new sparse mode; their existing AllGather behavior is unchanged.

## Execution structure

~~~mermaid
flowchart TD
    I[Local tokens and document metadata] --> P[Backend local preparation]
    P --> S[Forward S/M or backward G/N]
    S --> E{Summary exchange}
    E --> AG[AllGather]
    E --> AV[Document-routed AllToAllV]
    AG --> M[Ordered merge]
    AV --> M
    M --> H[Actual H_in or D_out]
    H --> L[Local attention or backward]
    AG --> C[Optional per-invocation forward M cache]
    C --> B[G-only backward and separate-input merge]
~~~

FLACPContext carries sequence and communication metadata. It must not own a shared mutable activation-cache slot. KDA/GDN autograd invocations own saved tensors; checkpoint scopes own entries retained across replay. The existing context, communication, summary, merge, and recompute modules provide the relevant responsibilities; no parallel per-operator transport hierarchy is needed.

## Sparse AllToAllV

A local interval may end one document, contain complete local documents, and begin another. Its outgoing forward summary describes its tail document. Its incoming forward state depends on preceding fragments of its head document.

CPU document boundaries determine the ordered send and receive counts. Forward routes a tail summary to ranks whose head continues that document. Reverse exchange transposes the dependency relation and uses native G/N for the head window. Compact received arrays preserve source order, so merge consumes the same contributing summaries as AllGather.

All ranks participate in an active collective, including locally empty participants with zero splits. The collective is skipped only when the entire plan has no cross-rank document dependency. This decision is derived consistently from shared global metadata; it does not require dynamic process-group construction. Device offsets and their CPU mirror remain immutable for the context lifetime.

For summary size Q, receive storage changes from P*Q to nrecv*Q. Sparse exchange also allocates nsend*Q outgoing storage and may copy one summary for several consumers. A long document spanning every rank can favor AllGather; sparse routing is intended for distributions with fewer relevant edges. Logical tensor bytes are not physical link traffic or measured peak memory.

Without transition caching, the sparse path transports complete S/M or G/N summaries. It does not change endpoint transition production or the merge's zero-state arithmetic.

## Backward-summary production

The Ascend preprocess omits backward N programs only when the invocation supplies cached forward transitions. G uses the existing recurrence and compact [HV, K, V] storage. The native Ascend merge consumes the separate M input. Generic backward production and merge retain their existing single-window full-summary APIs.

## Actual H0 reuse during checkpoint replay

Pass cp_recompute_context_fn as the context factory for non-reentrant PyTorch checkpointing. Original forward snapshots the actual compact CP entry for each call. Replay still performs local preparation and attention, but bypasses forward S/M production, exchange, and merge. Replay preserves the selected backward policy. The real backward exchange still runs.

Each checkpoint invocation owns its entries, allowing multiple calls and in-flight regions. Replay checks call order, layout, and context metadata. Per-call offsets derived by operators such as GDP may be recreated; their layout is checked, while the owning context's offsets retain identity/version checks. Cached entries are cleared after replay, including checkpoint early-stop and exceptions, or when an unused graph is discarded. It does not validate arbitrary mutation of input contents or distinguish swapped calls with identical signatures.

The supported execution scope is eager contiguous CP on Triton-Ascend with immutable metadata and identical configuration across ranks. Nested cache scopes, compile/graph capture, and a second retained-graph replay are explicitly unsupported. Pass the factory itself, not a reused pair of contexts.

For H96 and K=V128, one FP32 entry is 6 MiB per live CP call. This is independent of CP size and token length, but accumulates across layers and microbatches. It does not remove normal backward communication, convolution halo, or unrelated collectives.

## Optional forward-transition reuse

Set cache_transitions=True in build_cp_context for KDA or GDN on Triton-Ascend. The default is False. The option requires eager contiguous AllGather or sparse AllToAllV; zigzag, graph capture, and callers that cannot save the transitions are rejected.

Forward AllGather already receives every rank's local M. Retain a compact copy of only the successor matrices needed by this invocation's backward scan, and release the gathered S storage. These are original local maps, not one globally composed matrix.

Backward then produces G only, exchanges G, and reads G and the cached forward maps as separate inputs:

~~~text
D = 0
for j in reversed(relevant_successors):
    D = transpose(M[j]) @ D + G[j]
~~~

The native Ascend merge reads the two inputs directly, without materializing N or repacking G/N. Independent forward/reverse floating-point chains still require numerical qualification. Interior ranks in this successor interval contain one continuing document. Only the last successor may have different head/tail documents; it is merged first with zero terminal gradient, so its M does not affect the result. Its G still describes the correct head window. This contract does not cover nonzero public final-state gradients.

For AllGather at K=V, backward collective input falls from G+N to G. Forward still communicates S+M, so this is a 50% reduction in backward logical input bytes and a 25% reduction across one forward/backward pair, not a promise of equal runtime reductions.

For B1/H96/K128, retaining all P maps costs 6P MiB per invocation. Selecting only relevant successors bounds this by 6*(L_max-1) MiB, where L_max is the largest document rank span. The worst case remains O(P). Full forward AllGather still has O(P) temporary storage, and extracting a compact cache can temporarily coexist with the original gathered allocation. Memory qualification must include absolute allocated/reserved peaks and multiple live forward calls.

With sparse AllToAllV, the same forward collective sends tail S/M to relevant successors and tail M to relevant predecessors. Flattened split sizes count elements because the two payloads differ in size. Source-rank ordering places received predecessor S/M before successor M; clone the latter into compact storage so the cache does not retain the forward prefix. Backward exchanges G using the original transposed routing plan, aligned with the cached M order. Locally inactive ranks still enter a globally active collective; a globally inactive plan skips both collectives and returns empty M.

This reuses the same zero-terminal-gradient contract as AllGather. A terminal rank whose forward summary producer was skipped sends its initialized zero M; no endpoint entries are removed. Sparse forward logical input becomes E(A+2B), and backward becomes EA, where E is the number of routing edges, A is the size of S or G, and B is the size of M or N. Their total remains 2E(A+B), equal to uncached sparse exchange. The extra forward packing and compact cache clone are memory costs, not network savings.

## Cache ownership and replay integration

KDA/GDN return the compact M cache to their autograd invocation and store it with save_for_backward. FLACPContext contains only configuration/metadata. This follows ordinary saved-tensor hooks. With entry replay enabled, the invocation-local checkpoint scope also retains the read-only maps until replay hands them back to autograd; it cannot return H0 alone.

~~~text
Original forward: produce/exchange S/M; retain this call's H0 and relevant M
Replay:           reuse H0; recreate local token intermediates; preserve M for backward
Real backward:    produce/exchange G; merge using that call's M; finish local gradients
Cleanup:          release the invocation's retained values
~~~

Different calls and in-flight checkpoint regions may execute backward in reverse order. Scope entries clear on replay exit, early-stop, or exceptions. Discarding an unused graph releases its scope. Entry-cache replay rejects a second replay; ordinary autograd transition storage follows the usual retain_graph lifetime. No cache slot is shared between calls.

## Qualification before enabling the optional cache

Preserve current numerical tolerances. Separate layout-only merge checks with identical G/N from substitution of cached M.T for independently produced N. Check outputs and all supported input gradients against the existing references; add common-weight update comparisons before treating the policy as qualified for training.

Cover long documents, head/tail resets, disconnected chains, globally and locally empty dependencies, both state layouts, grouped value heads, and multiple in-flight calls. Check checkpoint replay suppresses only the intended forward collectives and that real backward still exchanges G.

Measure complete core forward/backward at local4K/8K and CP4/8, including cache-copy cost. Report absolute allocated/reserved peaks and retained forward memory. Do not infer large-CP latency from reduced FLOPs or from a single local timing.

Local validation covers the Triton-Ascend/HCCL path, including packed resets, full-core gradients, and multiple in-flight checkpoint invocations. Host tests cover metadata and unsupported-dispatch behavior. GPU/NCCL support for the new options is deferred; shared autograd default-path changes still require GPU regression coverage. Optional cache results must not be generalized to an untested model or large cluster.
