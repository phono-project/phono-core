# Cache and decoding semantics

Committed Chinese history is produced by the unconditional pass 1. Generation
uses pass 2 with pinyin cross-attention. These are different self-attention
states even for the same token at the same position: cross-attention in an
earlier decoder layer changes the input to later layers.

The last committed token is reused as the first conditional query. Its pass-2
self-attention KV remains visible throughout the current beam search, matching
the Python decoder's `prefix[:-1]` prefill followed by conditional decoding of
`prefix[-1]`. The persistent cache holds a single unconditional
copy of BOS and all committed IDs. The last position is excluded from the
generation prefix. All conditional states live in private beam buffers and
are discarded on return, cancellation or failure.
Selected text is committed through `fill`, which runs pass 1. It is never committed
by relabeling a conditional beam cache as history.

The pinyin encoder's projected cross-attention KV is a separate per-request
object. Invalidating that object alone cannot remove conditional information
already written into self-attention KV.

## Sliding history

Pass the same available committed text IDs to `get_auto` and `replace_context`.
The core aligns each slot against the tail of the snapshot before applying a
cold window limit. A 48-token cache can grow to 56 even when the application
always supplies the last 256 tokens. At 56, generation evicts eight rows.
Replaying the snapshot reuses the remaining 48. An oversized cold snapshot
starts at 48. For ambiguous repeated text the most recent occurrence wins
within a slot. Use `fill` for known appends, including repeated tokens.

Eviction retains the BOS attention sink and shifts pre-RoPE K/V for retained
tokens. This is not a simple stale-RoPE rotation bug. However, deep cached states
can still encode information from evicted text. Shifting them is an approximation
and is not generally equivalent to recomputing only the visible retained text.
The runtime currently preserves this policy. Tests or benchmarks requiring exact
fresh-history semantics should reset and prefill the retained text explicitly.

## Beam scores

Phono normalizes logits over each position's legal Chinese-character subset.
Scores accumulate these log probabilities. A baseline that normalizes over the
full vocabulary before masking can rank parent-beam expansions differently.
Preserving a published baseline's scoring rule is appropriate for an artifact
comparison; an architecture ablation should additionally control this rule.

## Verification builds

Set `PHONO_TEST_MODEL_DIR` to an extracted model package and run
`PHONO_REQUIRE_TEST_MODEL=1 pixi run test` after building. The model tests
exercise real fills, sliding windows, cancellation and multiple search widths.
See the [build guide](en-us/build.md) for the platform-specific setup.
