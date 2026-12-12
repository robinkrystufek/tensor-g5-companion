# Source and dependency provenance

- Executor, chat frontend, and verified installer derive from the private [Forge-GM-lab PR #110 source](https://github.com/robinkrystufek/Forge-GM-lab/tree/54c98f28f0b4c44ca69c687045fe869f0ce088fb/experiments/g5_pipeline). The C++ files were moved into one source directory and their relative includes updated.
- The adjacent LiteRT-LM checkout retains upstream Apache 2.0 terms and notices. Its [upstream source and license](https://github.com/google-ai-edge/LiteRT-LM/tree/v0.20.2) are separate from this companion.
- The Android arm64 constraint provider and Dawn are provisioned from the pinned upstream release. Build outputs use the locally built JNI library. Native Tensor functions execute against the installed device runtime.
- The locally provisioned compact Tensor G5 model derives from Google's Gemma 4 E4B IT weights, tokenizer and assistant. Model use and redistribution are subject to the applicable model licenses and Tensor SDK terms.
