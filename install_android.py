"""Install the hash-verified G5 text release on one selected Android device."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import uuid


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def install(model, bundle, adb, serial):
    def device(*args):
        return subprocess.run([adb,"-s",serial,*args],capture_output=True,text=True,check=True).stdout.strip()

    manifest = json.loads((bundle/"manifest.json").read_text(encoding="utf-8-sig"))
    files = {"model.litertlm": model}
    for name in ("gemma-g5","liblitertlm_jni.so","libGemmaModelConstraintProvider.so"):
        files[name] = bundle/name
    identity = manifest["files"]
    if set(files) != set(identity):
        raise ValueError("Unexpected runtime file list")
    for name,path in files.items():
        if path.stat().st_size != identity[name]["bytes"] or digest(path) != identity[name]["sha256"]:
            raise ValueError(f"Local file does not match release manifest: {name}")
    soc = device("shell","getprop","ro.soc.model")
    abi = device("shell","getprop","ro.product.cpu.abi")
    sdk = int(device("shell","getprop","ro.build.version.sdk"))
    if soc != "Tensor G5" or abi != "arm64-v8a" or sdk < 35:
        raise ValueError(f"Expected a Tensor G5 arm64 device with API 35 or later, found {soc}/{abi}/{sdk}")
    folder = f"/data/local/tmp/gemma-g5-{identity['model.litertlm']['sha256'][:12]}-{identity['gemma-g5']['sha256'][:12]}"
    device("shell","mkdir","-p",folder)
    for name,path in files.items():
        dest = f"{folder}/{name}"
        if device("shell",f"if test -f {dest}; then sha256sum {dest}; fi").split()[:1] == [identity[name]["sha256"]]:
            continue
        temporary = dest+"."+uuid.uuid4().hex+".partial"
        try:
            device("push",str(path),temporary)
            if device("shell","sha256sum",temporary).split()[0] != identity[name]["sha256"]:
                raise ValueError(f"Device transfer digest differs for {name}")
            device("shell","mv",temporary,dest)
        finally:
            device("shell","rm","-f",temporary)
    device("shell","chmod","755",folder+"/gemma-g5")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--adb",default="adb")
    parser.add_argument("--serial",required=True)
    args = parser.parse_args()
    print(install(args.model,args.bundle,args.adb,args.serial))
