# Tensor G5 companion

Run the compact Gemma 4 E4B IT text model on an Android arm64 phone with Google Tensor G5. The companion executes the model's ahead-of-time compiled graphs through the device's Tensor runtime. It supports greedy and sampled generation with MTP off or on, and rolling conversations with a 4,096-token working context.

## Smoke test

Use Python 3.11 or newer, Android platform-tools (`adb`), and a Tensor G5 phone running Android API 35 or newer. Enable USB debugging and authorize your host. Get the device serial with `adb devices`. Download `gemma-4-E4B-it-INT8-PLE-G5.litertlm` from the [model repository](https://huggingface.co/robinkrystufek/gemma-4-E4B-it-INT8-PLE-G5). Allow roughly 4.7 GB of free space on the phone for a first install.

With GitHub CLI signed in with access to both runtime repositories (`gh auth login`), run from any directory:

```sh
gh release download v0.1.0 --repo robinkrystufek/tensor-g5-companion --pattern tensor-g5-smoke.pyz --clobber && python3 tensor-g5-smoke.pyz "/path/to/gemma-4-E4B-it-INT8-PLE-G5.litertlm" --serial YOUR_ADB_SERIAL
```

The helper downloads the [companion release](https://github.com/robinkrystufek/tensor-g5-companion/releases/tag/v0.1.0) and [JNI release](https://github.com/robinkrystufek/litert-lm-tensor-g5/releases/tag/v0.20.2-g5.1) and retrieves the arm64 constraint provider from the [pinned Google upstream tree](https://github.com/google-ai-edge/LiteRT-LM/tree/5a1cfa11ddc9c46c81a9641224ab4204c1ae8f83/prebuilt/android_arm64). It verifies the model and runtime files against fixed SHA-256 values, checks the phone's ABI and device hashes, and sends a bounded prompt. It prints `DEVICE_DIR=/data/local/tmp/gemma-g5-…` and the reply. Repeating the command reuses device files with matching digests. Use `--no-device` to verify the downloads and local model without ADB, or `--assets DIR --provider FILE` to use copies you already have.

If both runtime repositories are public, you can download the smoke helper and assets without signing in:

```sh
curl -fLo tensor-g5-smoke.pyz https://github.com/robinkrystufek/tensor-g5-companion/releases/download/v0.1.0/tensor-g5-smoke.pyz && python3 tensor-g5-smoke.pyz "/path/to/gemma-4-E4B-it-INT8-PLE-G5.litertlm" --serial YOUR_ADB_SERIAL --public
```

## Run an installed copy

Set `serial` to your ADB serial and `device_dir` to the path printed by the smoke test.

```sh
adb -s "$serial" shell -t "cd '$device_dir' && LD_LIBRARY_PATH=. FORGE_CHAT_ROLLING=1 FORGE_CHAT_PREFIX_REUSE=1 FORGE_PREFILL_LOOKAHEAD=1 ./gemma-g5 model.litertlm --interactive"
```

Enter `/reset` to clear the conversation and `/quit` to exit. For automation, use `--chat` with a non-interactive ADB shell. Details are in [the chat protocol](CHAT.md).

For browser chat, clone this repository at `v0.1.0` and run:

```sh
python3 browser_chat.py "$device_dir" --serial "$serial"
```

Open the loopback address printed in the terminal. The browser client can stream replies, change the decode mode, and export or resume JSON transcripts.

## Sampling on Tensor G5

Build the modified companion from source and send a `sampling` object over [the JSON chat protocol](CHAT.md#sampling). Use `depth: 0` for ordinary sampling or `depth: 3` for Strategy B with fixed-three MTP. The stock LiteRT-LM v0.20.2 Tensor G5 path supports sampling with MTP off. Its MTP mode supports greedy decoding.

On Pixel 10 Pro, Strategy B completed all nine published fresh-prompt requests using temperature 1.0, top-p 0.95 and top-k 6 for both target and assistant. The model package and its compiled programs were unchanged.

| Prompt | Median native decode (tok/s) | Median TTFT (s) | Median visible tokens |
| --- | ---: | ---: | ---: |
| Logic | 15.02 | 0.470 | 254 |
| Thermodynamics | 12.60 | 0.424 | 180 |
| Prose | 10.71 | 0.422 | 158 |

The panel used three fresh replies per prompt, a 1,024-token limit and 15-second rests. Android reported thermal status 0. [Published prompt fixture and timing definitions](https://huggingface.co/robinkrystufek/gemma-4-E4B-it-INT8-PLE-G5/blob/d2ff9172d4863e33abec4b6ef8523db787255886/TEST_RESULTS.md#fresh-logic-thermodynamics-and-prose)

## Build from source

On Linux, check out the exact JNI source at [`ce3399a0269db601d95ad73bf1b9acbbfb7339d3`](https://github.com/robinkrystufek/litert-lm-tensor-g5/tree/ce3399a0269db601d95ad73bf1b9acbbfb7339d3) and follow its [Android arm64 build guide](https://github.com/robinkrystufek/litert-lm-tensor-g5/blob/v0.20.2-g5.1/STANDALONE-ANDROID.md). Keep the same `ANDROID_NDK_HOME` and `LITERT_ANDROID_PREBUILTS` settings. Build the companion from this repository, then prepare and install your local bundle:

```sh
model=/path/to/gemma-4-E4B-it-INT8-PLE-G5.litertlm
bash build.sh /path/to/litert-lm-checkout /path/to/jni-output out
python3 prepare_bundle.py out "$model" \
  --model-sha256 12fd85b14577fd3648ce2a2ee93c5d62acb44dc90b9584b028ab993970625efb
device_dir=$(python3 install_android.py "$model" --bundle out --serial "$serial")
```

[Source and dependency provenance](PROVENANCE.md).
