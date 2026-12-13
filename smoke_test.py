"""Provision pinned Tensor G5 artifacts and check a standalone chat turn."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

from install_android import install, verify_bundle


COMPANION_REPO = "robinkrystufek/tensor-g5-companion"
COMPANION_TAG = "v0.1.0"
JNI_REPO = "robinkrystufek/litert-lm-tensor-g5"
JNI_TAG = "v0.20.2-g5.1"
UPSTREAM_REF = "5a1cfa11ddc9c46c81a9641224ab4204c1ae8f83"
PROVIDER = "libGemmaModelConstraintProvider.so"
PROVIDER_URL = (
    "https://media.githubusercontent.com/media/google-ai-edge/LiteRT-LM/"
    f"{UPSTREAM_REF}/prebuilt/android_arm64/{PROVIDER}"
)
MODEL = {
    "bytes": 4618505088,
    "sha256": "12fd85b14577fd3648ce2a2ee93c5d62acb44dc90b9584b028ab993970625efb",
}
ARTIFACTS = {
    "gemma-g5": {
        "bytes": 609064,
        "sha256": "2ca52e3d7ba70c7c331d28ba54c30e309a7ccfbbb96bf76b238c2defada371d5",
    },
    "liblitertlm_jni.so": {
        "bytes": 59864960,
        "sha256": "234c0c83295f1b9236ebd8e9e33de726b4dda4d30ab83756115cdbe527e877d3",
    },
    PROVIDER: {
        "bytes": 19415656,
        "sha256": "c7c7188b831ae75fcc7ec6fe613118365b311995805423a4ca265372f07f4783",
    },
}


def fetch(url, destination, max_bytes):
    with urlopen(url, timeout=60) as response, destination.open("wb") as stream:
        remaining = max_bytes
        while chunk := response.read(min(remaining + 1, 1024 * 1024)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError(f"Download larger than expected: {destination.name}")
            stream.write(chunk)


def release_asset(repo, tag, name, bundle, public):
    if public:
        url = f"https://github.com/{repo}/releases/download/{tag}/{name}"
        fetch(url, bundle / name, ARTIFACTS[name]["bytes"])
        return
    command = ["gh", "release", "download", tag, "--repo", repo,
               "--pattern", name, "--dir", str(bundle)]
    try:
        subprocess.run(command, check=True, timeout=180)
    except FileNotFoundError as exc:
        raise RuntimeError("Install GitHub CLI and run gh auth login, or supply --assets") from exc


def provision(bundle, args):
    if args.assets is None:
        release_asset(COMPANION_REPO, COMPANION_TAG, "gemma-g5", bundle, args.public)
        release_asset(JNI_REPO, JNI_TAG, "liblitertlm_jni.so", bundle, args.public)
    else:
        for name in ("gemma-g5", "liblitertlm_jni.so"):
            shutil.copyfile(args.assets / name, bundle / name)
    if args.provider is None:
        fetch(PROVIDER_URL, bundle / PROVIDER, ARTIFACTS[PROVIDER]["bytes"])
    else:
        shutil.copyfile(args.provider, bundle / PROVIDER)
    manifest = {"files": {"model.litertlm": MODEL, **ARTIFACTS}}
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def smoke(adb, serial, folder):
    requests = (
        {"text": "What causes rain?", "max_tokens": 24, "depth": 3, "return_ids": True},
        {"close": True},
    )
    command = (
        f"cd {folder} && LD_LIBRARY_PATH=. FORGE_CHAT_ROLLING=1 "
        "FORGE_CHAT_PREFIX_REUSE=1 FORGE_PREFILL_LOOKAHEAD=1 "
        "./gemma-g5 model.litertlm --chat"
    )
    run = subprocess.run(
        [adb, "-s", serial, "shell", "-T", command],
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if run.returncode:
        raise RuntimeError(f"Companion exited {run.returncode}\n{run.stderr.strip()}")
    events = [json.loads(line) for line in run.stdout.splitlines()]
    if [event.get("event") for event in events] != ["ready", "started", "response", "closed"]:
        raise RuntimeError(f"Unexpected chat events: {run.stdout.strip()}\n{run.stderr.strip()}")
    ready, _, reply, _ = events
    if ready.get("context") != 4096 or not reply.get("text", "").strip() or not reply.get("token_ids"):
        raise RuntimeError(f"Expected a nonempty 4,096-context chat response: {reply}")
    return reply["text"].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="the release's compact P128 .litertlm file")
    parser.add_argument("--serial", help="the serial from adb devices")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--no-device", action="store_true", help="verify all inputs without adb")
    parser.add_argument("--public", action="store_true", help="use GitHub's public release URLs")
    parser.add_argument("--assets", type=Path, help="use a local copy of the two runtime assets")
    parser.add_argument("--provider", type=Path, help=f"use a local copy of {PROVIDER}")
    args = parser.parse_args()
    if not args.no_device and not args.serial:
        parser.error("--serial is required for device execution")
    try:
        if not args.model.is_file() or args.model.stat().st_size != MODEL["bytes"]:
            raise ValueError(f"Expected the {MODEL['bytes']}-byte compact P128 model at {args.model}")
        with tempfile.TemporaryDirectory(prefix="tensor-g5-smoke-") as path:
            bundle = Path(path)
            provision(bundle, args)
            if args.no_device:
                verify_bundle(args.model, bundle)
                print("Compact model and all three runtime files verified.")
            else:
                folder = install(args.model, bundle, args.adb, args.serial)
                print(f"DEVICE_DIR={folder}", flush=True)
                print(smoke(args.adb, args.serial, folder))
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        if exc.cmd[0] == "gh":
            detail = "Run gh auth login with access to both repositories, or supply --assets."
        parser.exit(1, f"Tensor G5 smoke test failed: {exc}\n{detail}\n")
    except (OSError, URLError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Tensor G5 smoke test failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
