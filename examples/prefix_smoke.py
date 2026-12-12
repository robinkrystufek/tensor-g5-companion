"""Verify two-turn prefix reuse on a Tensor G5 companion installed by install_android.py."""
import argparse
import json
from pathlib import Path
import re
import subprocess


SCENE = (
    "The crew mapped a flooded railway tunnel beside the north pier. It has a slate floor, "
    "a blue guide rope, copper lamps, three stone benches, and a sealed maintenance door. "
)


def smoke(adb, serial, device_dir, evidence):
    if not re.fullmatch(r"/data/local/tmp/gemma-g5-[0-9a-f]{12}-[0-9a-f]{12}", device_dir):
        raise ValueError("Expected the versioned directory returned by install_android.py")
    command = (
        f"cd {device_dir} && LD_LIBRARY_PATH=. FORGE_CHAT_PREFIX_REUSE=1 "
        "./gemma-g5 model.litertlm --chat"
    )
    requests = (
        {
            "text": SCENE * 35 + "Remember the password topaz. Reply only OK.",
            "max_tokens": 8,
        },
        {
            "text": "Which word did I ask you to remember? Reply with that word only.",
            "max_tokens": 8,
        },
        {"close": True},
    )
    run = subprocess.run(
        [adb, "-s", serial, "shell", "-T", command],
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if evidence:
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "prefix-smoke.jsonl").write_text(run.stdout, encoding="utf-8")
        (evidence / "prefix-smoke-native.log").write_text(run.stderr, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(f"Companion exited {run.returncode}\n{run.stderr}")
    events = [json.loads(line) for line in run.stdout.splitlines()]
    if [event["event"] for event in events] != [
        "ready", "started", "response", "started", "response", "closed"
    ]:
        raise RuntimeError(f"Unexpected session events: {events}")
    cold, warm = events[2], events[4]
    reused = warm["cached_prompt_tokens"]
    native_rows = [int(value) for value in re.findall(
        r"^PREFILL [^\n]*\breused_rows=(\d+)\b", run.stderr, re.MULTILINE
    )]
    if cold["cached_prompt_tokens"] != 0 or reused <= 0 or native_rows != [0, reused]:
        raise RuntimeError(f"Prefix reuse counters differ: {reused=} {native_rows=}")
    if warm["text"].strip() != "topaz":
        raise RuntimeError(f"Expected 'topaz', received {warm['text']!r}")
    return {"reused_rows": reused, "reply": warm["text"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_dir")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial", required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(smoke(args.adb, args.serial, args.device_dir, args.evidence)))
