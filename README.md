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
