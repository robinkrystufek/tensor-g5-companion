# Tensor G5 companion

Android arm64 text executor for the compact 4096-token Gemma 4 E4B IT Tensor G5 package. The companion loads the AOT functions from the local model file and calls the Tensor runtime already installed on the phone. It uses LiteRT-LM to render the model's prompt template and uses the bundled SentencePiece tokenizer. Greedy decoding supports the original dense assistant with three proposals or ordinary target decoding. Source provenance is recorded in [PROVENANCE.md](PROVENANCE.md).

The documented model uses Google's original INT8 shared PLE projection and the original model weights. Obtain the compatible Tensor G5 package from the [private package qualification](https://github.com/robinkrystufek/Forge-GM-lab/blob/54c98f28f0b4c44ca69c687045fe869f0ce088fb/docs/research/pr110-envelope/GOOGLE-INT8-PLE.md). Its SHA-256 is `937332532c1c3ee95ba78e99fd2fc9b81c682dcc89b44d6dc38680fbfb2e6dc1`. This package has a different native graph contract from a stock GPU `.litertlm` export.

## Build

Use the [pinned LiteRT-LM source](https://github.com/robinkrystufek/litert-lm-tensor-g5/tree/ce3399a0269db601d95ad73bf1b9acbbfb7339d3) and follow its [Android JNI build instructions](https://github.com/robinkrystufek/litert-lm-tensor-g5/blob/ce3399a0269db601d95ad73bf1b9acbbfb7339d3/STANDALONE-ANDROID.md). Keep the same `ANDROID_NDK_HOME` and `LITERT_ANDROID_PREBUILTS` settings for this build. On the Linux host, run:

```sh
bash build.sh /path/to/litert-lm-checkout /path/to/jni-output out
python3 prepare_bundle.py out /path/to/google-int8-ple-4096.litertlm \
  --model-sha256 937332532c1c3ee95ba78e99fd2fc9b81c682dcc89b44d6dc38680fbfb2e6dc1
```

## Run

Use Python 3.11 or newer and Android platform tools. Select an ADB-authorized Tensor G5 phone with Android API 35 or newer. The installer verifies local and device file digests and prints the versioned device directory.

```sh
serial=YOUR_ADB_SERIAL
device_dir=$(python3 install_android.py /path/to/google-int8-ple-4096.litertlm \
  --bundle out --serial "$serial")
adb -s "$serial" shell -t "cd '$device_dir' && LD_LIBRARY_PATH=. ./gemma-g5 model.litertlm --interactive"
```

Enter messages at the prompt, `/reset` to clear history and `/quit` to exit. The same process retains completed turns and rebuilds the prompt on each turn. The 4,096-token context includes the rendered conversation and output.

For a minimal unattended run, start the same executable with `--chat`. It emits newline-delimited JSON and waits for input. The following submits one bounded public prompt and closes the session:

```sh
printf '%s\n' '{"text":"What causes rain?","max_tokens":24,"stream":true}' '{"close":true}' |
  adb -s "$serial" shell -T "cd '$device_dir' && LD_LIBRARY_PATH=. ./gemma-g5 model.litertlm --chat"
```

Read the `ready` event before sending a request interactively. A turn emits `started`, optional cumulative `partial` events and one `response`. Use `depth: 0` for ordinary target decoding or `return_ids: true` for the prompt and generated token IDs. Request `{"reset":true}` to clear the retained turns. Diagnostics use stderr.

## Verify prefix reuse

Set `FORGE_CHAT_PREFIX_REUSE=1` on the phone's companion process to retain exact committed prompt rows across turns. The default replays the full rendered prompt. A warm response reports the reused count as `cached_prompt_tokens`. The native prefill diagnostic reports the same count as `reused_rows`.

The two-turn smoke test enables reuse, checks that the first turn is cold, and requires the warm turn to reuse rows and return `topaz`.

```sh
python3 examples/prefix_smoke.py "$device_dir" --serial "$serial"
```

## Continuous conversations on Tensor G5

The ordered-ring variant uses a chronological 576-slot local cache for decoding with the dense assistant. The four-cut compact package uses a resident 640-slot local prefill cache and 4,096-slot global history. The executor detects either prefill layout from the supplied package. [Package and qualification](https://github.com/robinkrystufek/Forge-GM-lab/blob/experiment/e4b-g5-compilation-pipeline/docs/research/pr110-envelope/P128-COMPACT-CHAT.md)

```sh
model=/path/to/gemma-e4b-p640-ring-dense.litertlm
python3 prepare_bundle.py out "$model" --model-sha256 12fd85b14577fd3648ce2a2ee93c5d62acb44dc90b9584b028ab993970625efb
device_dir=$(python3 install_android.py "$model" --bundle out --serial "$serial")
adb -s "$serial" shell -T "cd '$device_dir' && LD_LIBRARY_PATH=. FORGE_CHAT_ROLLING=1 FORGE_CHAT_PREFIX_REUSE=1 FORGE_PREFILL_LOOKAHEAD=1 ./gemma-g5 model.litertlm --chat"
```

Wait for `ready`, send one JSON object per line, and wait for `response` before each follow-up. Send the system message once.

```jsonl
{"messages":[{"role":"system","content":"Keep a field notebook. Use metric units."},{"role":"user","content":"We measured 14 mm of rain overnight. Start today's entry."}],"max_tokens":96}
{"text":"Add a 7 mm observation from this afternoon and give today's total.","max_tokens":96}
```

The process can continue across repeated 4,096-token rollovers. Each request reserves `max_tokens` for its response, keeps the initial system message and the latest user input, and drops the oldest complete user/assistant pairs until the rendered prompt fits. `window.active_turn_ids` and `window.evicted_turn_ids` report which turns remain. An oversized system-plus-user pair returns an error. Changed causal histories are prefilled at their new positions. `cached_prompt_tokens` counts the matching rows retained from the preceding request. The working attention span is 4,096 tokens. See the [protocol and controls](https://github.com/robinkrystufek/Forge-GM-lab/blob/experiment/e4b-g5-compilation-pipeline/docs/research/pr110-envelope/ROLLING-CHAT.md).

For short follow-ups, `FORGE_RING_INCREMENTAL_SEED=1` can also retain the compact local rows across requests. When an exact previous prefix reaches the prior committed cursor, it copies only the newly prefilled suffix. It falls back to a full local seed after eviction or a nonmatching prefix. On Pixel, 15 signed turns matched full seeding. Median request time for short follow-ups within the same origin fell from 798 to 729 ms. [Incremental seeding evidence](https://github.com/robinkrystufek/Forge-GM-lab/blob/experiment/e4b-g5-compilation-pipeline/docs/research/pr110-envelope/CHRONOLOGICAL-REBASE.md)

For the separate sidecar layout, prepare the original Google model bundle with the SHA-256 given above. Pass `--ordered-kv /path/to/sidecar` to `install_android.py`. It verifies all three caller-supplied files. Add `FORGE_RING_W8_GRAPH=./ring FORGE_RING_W8_ONLY=1` to the phone command for that layout.

To reduce how often a long exchange has to prefill again, add `FORGE_CHAT_ROLL_HEADROOM=1152` to the phone command. It applies only when the next rendered prompt and reply budget would exceed the limit. It can drop several complete old pairs at once. On an eight-turn Pixel panel this reduced total client time from 55.79 to 40.92 seconds, with different intermediate histories. Leave the setting unset to keep the most recent complete turns that fit. [Timing and retained messages](https://github.com/robinkrystufek/Forge-GM-lab/blob/experiment/e4b-g5-compilation-pipeline/docs/research/pr110-envelope/ROLLING-CHAT.md)


### Preparing an expected eviction

A client with rolling chat and prefix reuse enabled can send the following JSON message while the user is reading a reply.

```json
{"prepare":{"evict_turns":1}}
```

Wait for the `prepared` event, then send the next `text` request normally. Preparation replays the predicted retained history into the existing cache. The visible conversation changes only when the next response succeeds. The reply reports `prepared_prompt_tokens` when its actual eviction count and token prefix match. A miss replays the actual history. During preparation a client can interrupt the resident PID from its `ready` event with `SIGUSR1`, wait for `cancelled`, and send the user's turn.

The ordered local buffers now inherit the default rare CPU-access hint. `FORGE_RING_RARE_LOCAL=0` restores the previous mapping. `FORGE_PREFILL_LOOKAHEAD=1` prepares the next P128 block's input embeddings during the current accelerator call. Multi-block prefill uses an additional 6.5 MiB of temporary host storage. `FORGE_RING_LOOKUP_TAIL=1` experimentally fills spare W8 lanes with a continuation found in the current request after three dense assistant guesses. Both options retain the usual target verification. [Pixel measurements and controls](https://github.com/robinkrystufek/Forge-GM-lab/blob/experiment/e4b-g5-compilation-pipeline/docs/research/pr110-envelope/FULL-PERFORMANCE-BUDGET.md)

## Browser chat

From the same host as ADB, use the installed directory printed by the installer:

	python browser_chat.py DEVICE_DIRECTORY --serial YOUR_ADB_SERIAL

Open the loopback address printed in the terminal in a current Chromium-based browser. Use `--adb` for a custom ADB executable and `--port` to change the port. Add `--sidecar` for an installation made with `--ordered-kv`. On a shared phone, run the server and browser interactions within the authorized device reservation. Stop the server with Ctrl+C before releasing the device.

The chat keeps one native process resident and displays streamed text, reply timing, reused prompt tokens, and optionally token IDs. Set the system message, reply budget, stream mode, and ordinary or dense assistant decoding in Settings. Runtime flags expose rolling history, exact prefix reuse, headroom, incremental ring seeding, rare CPU access, P128 lookahead, and lookup-tail verification. Incremental P128 masks are enabled by default. They update the changed part of each attention mask between adjacent prefill blocks. Set `FORGE_PREFILL_DELTA_MASK=0` or clear the checkbox to reproduce the full-write control. When rolling and prefix reuse are enabled, **Prepare eviction** sends an explicit prediction for the number of oldest active turns to drop. Flags that affect the process take effect on the next message. The active history is sent again after a restart, a system-message edit, or an import.

**Export JSON** downloads the transcript, active turn count, token IDs if requested, and settings. **Import JSON** restores that format and resumes the active history on the next message. The dashed message cards mark turns already evicted from the native context. **New chat** clears the page conversation. Export before closing or refreshing the page to keep the transcript.
