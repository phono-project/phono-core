# Runtime and model contract

## Resources and execution

SDK 0.2 accepts extracted model 3.0, program contract 2.0 and dictionary 1.0. The manifest defines vocabulary sizes, dimensions, windows, KV slots, codebooks and retrieval budgets. The loader checks file digests, tensors and PTE methods. ET runs the backbone and term encoder. Native code handles F32 lookup, rotary positions, sparse W8A8 projection, RVQ and search. Segmentation keeps its separate BHWC graph contract.

Dictionary rows carry a surface, full reading and nullable codes. The encoding ID binds the term graph, shared embeddings, vocabularies, codebooks and codec layout. Incompatible dictionaries are skipped with diagnostics. Reload snapshots after editing. Encode the entire word and select uncommitted positions on boundary hits. In memory, length buckets use mixed-radix character/reading pairs and byte widths derived from each bucket's row count.

## Sessions and history

Use sessions on one engine serially. Each context holds one unconditional cache shaped [self slots, 2, 1, window, heads, head width]. BOS occupies position zero. Fill returns pre-RoPE K and raw V. Reads rotate K in temporary storage. Append computes only new IDs. Replacement reuses the common prefix and shortening truncates it. Overflow preserves BOS and reduces the resulting history to max_history_length minus slack_interval. At exactly the cap this happens before generation. Retained deeper states still reflect evicted tokens, so sliding can differ from a fresh fill of the suffix.

Generation reads BOS through the penultimate committed character and evaluates the final one with cross attention. Empty history starts with BOS. Pinyin and term memories start at position one and queries at zero. Session beam_size defaults to 3 and accepts 1–256. Each step runs chunks of up to lanes paths, ignores padded rows and ranks all expansions together. Speculative KV is private to the call. Cancellation is checked between batches and preserves successful fills. The engine getter reports the default width and the session getter the configured width.

## Context Slot Management

ContextManager maintains a set of context slots, each holding contiguous-memory views of the pre-model self-attention KV cache and the context id sequence. Slots are evicted and reused by cost evaluation: prefix reuse truncates the trailing tail directly; BOS-protected left-shift reuse drops the oldest tokens and retains the matched suffix; when no reusable match exists, the weakest slot is chosen for recalculation. The minimum matched-suffix length is controlled by min_accept_context, the slack left for window reuse by slack_interval, and the slot value decays with usage frequency, controlled by trial_ratio, decay_alpha and decay_lambda.
