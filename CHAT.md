# Chat protocol

Launch the installed device executable using `--chat` and ADB `shell -T`. Diagnostics go to stderr. Wait for the JSON `ready` event, then send one JSON object per line. Wait for the `response` event before each follow-up.

```jsonl
{"messages":[{"role":"system","content":"Keep a field notebook. Use metric units."},{"role":"user","content":"We measured 14 mm of rain overnight. Start today's entry."}],"max_tokens":96,"stream":true}
{"text":"Add a 7 mm observation from this afternoon and give today's total.","max_tokens":96,"return_ids":true}
{"close":true}
```

A turn emits `started`, optional cumulative `partial` updates, and one `response`. Set `depth` to 0 for ordinary decoding or 3 for the dense assistant. Set `return_ids` to include the prompt and generated token IDs. Send `{"reset":true}` to clear retained turns.

With `FORGE_CHAT_ROLLING=1`, each turn reserves the requested output budget and retains the system message and latest user message. It drops the oldest complete user/assistant pairs as needed. `window.active_turn_ids` and `window.evicted_turn_ids` identify the resulting window. An oversized system-plus-user input returns an error.

`FORGE_CHAT_PREFIX_REUSE=1` keeps the exact committed rows for the next turn. The response's `cached_prompt_tokens` reports reused rows. To check the counters against native diagnostics, run `python3 examples/prefix_smoke.py "$device_dir" --serial "$serial"` from a source checkout.

`FORGE_PREFILL_LOOKAHEAD=1` overlaps preparation of the next P128 input block with the current call, using up to 6.5 MiB of temporary host storage. The compact model's incremental P128 masks are on by default. Set `FORGE_PREFILL_DELTA_MASK=0` to update the full mask between blocks. Other opt-in controls include `FORGE_CHAT_ROLL_HEADROOM` to reserve additional context on eviction, `FORGE_RING_INCREMENTAL_SEED=1` to preserve matching local cache rows across requests, and `FORGE_RING_LOOKUP_TAIL=1` to test continuation-filled spare verification lanes.

With rolling and exact prefix reuse enabled, send `{"prepare":{"evict_turns":1}}` to prefill an expected eviction in advance. Wait for `prepared` before the next request. A matching turn reports `prepared_prompt_tokens`. If the predicted prefix differs, the executor prefills the actual history. Use the PID from `ready` with `SIGUSR1` during preparation to cancel it. Wait for `cancelled`.

The browser chat offers the same runtime controls, including **Prepare eviction**. It restores the active conversation from an exported JSON transcript and keeps one native process running. **New chat** clears the conversation shown on the page.
