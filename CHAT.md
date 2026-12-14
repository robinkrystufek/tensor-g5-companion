# Chat protocol

Launch the installed device executable using `--chat` and ADB `shell -T`. Diagnostics go to stderr. Wait for the JSON `ready` event, then send one JSON object per line. Wait for the `response` event before each follow-up.

```jsonl
{"messages":[{"role":"system","content":"Keep a field notebook. Use metric units."},{"role":"user","content":"We measured 14 mm of rain overnight. Start today's entry."}],"max_tokens":96,"stream":true}
{"text":"Add a 7 mm observation from this afternoon and give today's total.","max_tokens":96,"return_ids":true}
{"close":true}
```

A turn emits `started`, optional cumulative `partial` updates, and one `response`. Set `depth` to 0 for ordinary decoding or 3 for the dense assistant. Set `return_ids` to include the prompt and generated token IDs. Send `{"reset":true}` to clear retained turns.

## Sampling

With a sampling-enabled companion build, add a `sampling` object to a generation request.

```json
{"text":"Continue the notebook in one paragraph.","depth":3,"max_tokens":96,"sampling":{"temperature":1.0,"top_k":6,"top_p":0.95,"seed":42}}
```

The sampler keeps the highest `top_k` scores, applies temperature and softmax within that set, then retains the smallest prefix whose mass reaches `top_p`. The defaults are temperature 1, top-k 40 and top-p 0.95. Top-k 0 keeps the entire vocabulary. Temperature 0, top-k 1 and top-p 0 select the greedy fast path.

Use depth 0 for ordinary sampling and depth 3 for Strategy B with MTP. The assistant inherits the target sampling parameters. A nested `assistant` object can override `temperature`, `top_k` or `top_p`. The verifier uses the resulting assistant probabilities for acceptance and corrections. Depths 1, 7 and `"adaptive"` are also available with a sampling request.

The optional unsigned 64-bit seed starts two streams for the request. Successful sampled responses save the progressed streams for later requests without an explicit seed. Both streams start from seed zero in a new or reset session. Prefix reuse, eviction and idle preparation preserve stream positions. Cancelled turns discard their staged draws. Greedy requests leave the streams untouched unless they explicitly set a seed. Compare seeded transcripts within the same decoding mode, sampling settings and runtime revision.

With `FORGE_CHAT_ROLLING=1`, each turn reserves the requested output budget and retains the system message and latest user message. It drops the oldest complete user/assistant pairs as needed. `window.active_turn_ids` and `window.evicted_turn_ids` identify the resulting window. An oversized system-plus-user input returns an error.

`FORGE_CHAT_PREFIX_REUSE=1` keeps the exact committed rows for the next turn. The response's `cached_prompt_tokens` reports reused rows. To check the counters against native diagnostics, run `python3 examples/prefix_smoke.py "$device_dir" --serial "$serial"` from a source checkout.

`FORGE_PREFILL_LOOKAHEAD=1` overlaps preparation of the next P128 input block with the current call, using up to 6.5 MiB of temporary host storage. The compact model's incremental P128 masks are on by default. Set `FORGE_PREFILL_DELTA_MASK=0` to update the full mask between blocks. Other opt-in controls include `FORGE_CHAT_ROLL_HEADROOM` to reserve additional context on eviction, `FORGE_RING_INCREMENTAL_SEED=1` to preserve matching local cache rows across requests, and `FORGE_RING_LOOKUP_TAIL=1` to test continuation-filled spare verification lanes.

With rolling and exact prefix reuse enabled, send `{"prepare":{"evict_turns":1}}` to prefill an expected eviction in advance. Wait for `prepared` before the next request. A matching turn reports `prepared_prompt_tokens`. If the predicted prefix differs, the executor prefills the actual history. Use the PID from `ready` with `SIGUSR1` during preparation to cancel it. Wait for `cancelled`.

The browser chat offers the same runtime controls, including **Prepare eviction**. It restores the active conversation from an exported JSON transcript and keeps one native process running. **New chat** clears the conversation shown on the page.
