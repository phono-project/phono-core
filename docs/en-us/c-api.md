# C ABI call convention

`libphono_core` exports the exception-safe C ABI declared in `interface/phono_api.h`. Handles are opaque and every failure is a `phono_status`; `phono_last_error_message()` supplies a thread-local diagnostic.

## Typical flow

1. Load versioned `engine_config.json` with `phono_engine_create`.
2. Inspect segmenter availability and load diagnostics with `phono_engine_info_json`.
3. Send raw pinyin through `phono_engine_segment_pinyin`; its response already contains legal `pinyin_ids`.
4. Create a context manager and session using versioned `context_manager.json`, then call `phono_session_generate`.
5. Commit a candidate with `phono_session_fill` and repeat.

The segmentation endpoint automatically uses scorer-Viterbi when the package contains a usable segmenter and checked FMM otherwise. Its complete request and response schema is specified in [Smart Pinyin Segmentation](pinyin-segmentation.md).

```c
phono_engine* engine = NULL;
phono_status status = phono_engine_create(model_dir, engine_config_json, &engine);
if (status != PHONO_OK) {
    fprintf(stderr, "%s: %s\n", phono_error_name(status),
            phono_last_error_message());
}

char* result_json = NULL;
status = phono_engine_segment_pinyin(
    engine, "{\"schema_version\":\"1.0\",\"input\":\"nihaoma\"}",
    &result_json);
/* Parse pinyin_ids and invalid_ranges, then release the JSON. */
phono_free(result_json);
```

## Status codes

| Status | Meaning |
| --- | --- |
| `PHONO_OK` | Success |
| `PHONO_INVALID_ARGUMENT` | Null, negative count, invalid ID, or similar API misuse |
| `PHONO_CONTEXT_LIMIT_EXCEEDED` | Context exceeds the pre-model hard limit |
| `PHONO_PINYIN_LIMIT_EXCEEDED` | Character or syllable window exceeds its configured limit |
| `PHONO_INVALID_PINYIN` | No valid strict route, or safe deletion produced empty input |
| `PHONO_NO_CANDIDATES` | Generation found no valid candidate |
| `PHONO_CANCELLED` | Cancellation callback aborted generation and cursors were rolled back |
| `PHONO_MODEL_ERROR` | Package load or model execution failure |
| `PHONO_CONFIG_ERROR` | Invalid JSON configuration, request, or schema version |
| `PHONO_STORAGE_ERROR` | Cannot open the user database, incompatible schema or failed transaction |
| `PHONO_BUSY` | Encoding already in progress on this handle. Wait before starting another run or changing models |

`phono_error_name` returns the stable symbolic name.

## Configuration and sessions

Engine/tokenizer policy and context/session policy are different JSON inputs; see [Runtime configuration](core-config.md). A session binds no context slot. Every operation receives an explicit `phono_context`, so one session can drive multiple slots. Passing no `context_ids` to generation reuses committed slot history. A nonzero cancellation callback aborts between steps and restores `current_seqlen` to `history_seqlen`.

## Ownership

- Strings returned by `phono_engine_info_json`, `phono_engine_segment_pinyin`, and `phono_tokenizer_decode` use `phono_free`.
- Arrays returned by `phono_tokenizer_encode_context` use `phono_free`.
- `phono_generate_result` internals use `phono_generate_result_free`.
- Engine, manager, and session handles use their matching destroy functions.
- Context handles are borrowed from the manager and must not be freed.

The complete declarations remain the authoritative function list in `interface/phono_api.h`. `cli_demo_capi` and `ime_demo_capi` are end-to-end C ABI examples; both display the selected segmentation route and invalid ranges.

## User lexicons and dynamic retrieval

One application instance owns a writable SQLite file. Sessions can share its in-memory index. Keep packaged read-only dictionaries separate and load them through the engine configuration.

1. Open or create a database with `phono_lexicon_open`. Offline editing needs no model. A key consists of a UTF-8 surface and lowercase full syllables separated by single spaces. Convert apostrophes between syllables in legacy records to spaces before import.
2. Submit a transaction with `phono_lexicon_apply`. SET assigns a positive frequency, ADD increments by a positive amount and REMOVE deletes a key. To rename or change a reading, remove the old key and insert the new one in the same batch. Frequency changes preserve codes.
3. Call `phono_lexicon_bind_model` on a worker to share immutable model resources and restore cached entries. Changes to the encoding identity or maximum word length invalidate cached codes and retry unsupported entries. Binding the same engine again is a no-op when idle. Switching engines disables the old index. Attach sessions with `phono_session_set_lexicon`.
4. Inserts are pending until the caller runs synchronous `phono_lexicon_encode_pending` on a worker. Try batches of 64. The loop picks up concurrent inserts. If there are pending rows at bind time, dynamic recall stays disabled until the queue drains. Later incremental encoding keeps the live index available. Removal affects subsequent recalls immediately. Discard stale in-flight results in the frontend. No history refill is needed.

The progress callback borrows a snapshot before each batch and at completion. Edits may change `total = encoded + unsupported + pending`. Cancellation is polled before each word and before commit. Returning nonzero yields `PHONO_CANCELLED` and discards the unfinished batch. Committed work survives reopening. Callbacks run on the caller thread outside database and index locks and may query or edit entries. IDs are never reused, so a stale task cannot update a reinserted word. Cancel and join the worker before destroying handles.

`phono_lexicon_info_json` reports the counts, encoding identity, running flag and index readiness. Page through `phono_lexicon_list_json` starting at after_id=0, advancing by the last returned id. Each entry includes id, surface, reading, frequency and state. `phono_lexicon_lookup_json` returns JSON null for a missing key and includes encoding_id and a codes byte array for encoded entries. Release all three results with `phono_free`. Unsupported entries remain available for rule-based suggestions.

For independent storage, use `phono_dynamic_dict_create`, `upsert`, `remove` and `clear` with full-word codes and the matching encoder identity. Bind with `phono_session_set_dynamic_dict`. Both session setters replace any existing binding. Pass NULL to detach. Sessions retain the index even when its owner handle is destroyed. Serialize binding with generation on the same session. Index edits can overlap retrieval. Within each span dynamic matches precede static ones and duplicate entries count once.
