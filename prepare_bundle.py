"""Create an installer manifest for a local Android build and a known model."""
import argparse
import json
from pathlib import Path
import re

from install_android import digest


def prepare(bundle, model, expected_model_hash):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_model_hash):
        raise ValueError("Expected a lowercase SHA-256 hex digest")
    files = {"model.litertlm": model}
    for name in ("gemma-g5", "liblitertlm_jni.so", "libGemmaModelConstraintProvider.so"):
        files[name] = bundle / name
    identities = {
        name: {"bytes": path.stat().st_size, "sha256": digest(path)}
        for name, path in files.items()
    }
    if identities["model.litertlm"]["sha256"] != expected_model_hash:
        raise ValueError("Model SHA-256 differs from the expected package")
    manifest = bundle / "manifest.json"
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"files": identities}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--model-sha256", required=True)
    args = parser.parse_args()
    prepare(args.bundle, args.model, args.model_sha256)
