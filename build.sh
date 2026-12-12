#!/usr/bin/env bash
set -euo pipefail
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to Android NDK r30}"
: "${LITERT_ANDROID_PREBUILTS:?Set LITERT_ANDROID_PREBUILTS to the locally provisioned arm64 libraries}"
[[ $# == 3 ]] || { echo "usage: $0 LITERT_LM_CHECKOUT JNI_OUTPUT BUNDLE_DIRECTORY" >&2; exit 64; }
lm=$(realpath "$1")
jni=$(realpath "$2")
output=$(realpath -m "$3")
root=$(cd "$(dirname "$0")" && pwd)
expected_revision=ce3399a0269db601d95ad73bf1b9acbbfb7339d3
[[ $(git -C "$lm" rev-parse HEAD) == "$expected_revision" ]] || {
    echo "Build and supply the pinned LiteRT-LM checkout $expected_revision" >&2
    exit 65
}
bazel_bin=$(cat "$jni/bazel-bin.path")
external=$(realpath "$bazel_bin/../../../../../external")
cc="${ANDROID_CXX:-$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++}"
provider=libGemmaModelConstraintProvider.so
(
    cd "$LITERT_ANDROID_PREBUILTS"
    sha256sum --check "$lm/android-prebuilts.sha256"
)
mkdir -p "$output"
"$cc" -std=c++17 -Wall -Wno-sign-compare -Wno-missing-field-initializers -O2 -fPIE -pie -static-libstdc++ \
    -Wl,-z,max-page-size=16384 -Wl,-rpath,'$ORIGIN' \
    -I"$external/org_tensorflow" -I"$external/flatbuffers/include" \
    -I"$lm" -I"$external/com_google_absl" -I"$external/com_google_protobuf/src" \
    -I"$external/nlohmann_json/include" -I"$external/sentencepiece" \
    -I"$bazel_bin" -I"$external/litert/litert/vendors/google_tensor/dispatch" \
    "$root/src/session.cc" -L"$jni" -llitertlm_jni -landroid -llog -ldl -o "$output/gemma-g5"
install -m 0644 "$jni/liblitertlm_jni.so" "$output/liblitertlm_jni.so"
install -m 0644 "$LITERT_ANDROID_PREBUILTS/$provider" "$output/$provider"
