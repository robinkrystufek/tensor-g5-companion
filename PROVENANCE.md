# Source and dependency provenance

- Executor, chat frontend, and verified installer derive from the private [Forge-GM-lab PR #110 source](https://github.com/robinkrystufek/Forge-GM-lab/tree/54c98f28f0b4c44ca69c687045fe869f0ce088fb/experiments/g5_pipeline). The C++ files were moved into one source directory and their relative includes updated.
- The adjacent LiteRT-LM checkout retains upstream Apache 2.0 terms and notices. Its [upstream source and license](https://github.com/google-ai-edge/LiteRT-LM/tree/v0.20.2) are separate from this companion.
- The Android arm64 constraint provider and Dawn are provisioned from the pinned upstream release. Build outputs use the locally built JNI library. Native Tensor functions execute against the installed device runtime.
- The locally provisioned compact Tensor G5 model derives from Google's Gemma 4 E4B IT weights, tokenizer and assistant. Model use and redistribution are subject to the applicable model licenses and Tensor SDK terms.

The signed suffix-only route migration comes from [cfa20770](https://github.com/robinkrystufek/Forge-GM-lab/commit/cfa207703f233d1389029a1c316a915f97c0fa7e). The optional persistent prefix comes from [8f340eb8](https://github.com/robinkrystufek/Forge-GM-lab/commit/8f340eb8c26a61b0d2e5f68b939c340c244e1bcb). The public-input smoke fixture is adapted from that PR's [exact parity panel](https://github.com/robinkrystufek/Forge-GM-lab/blob/5df143056be387f41b9254899c3fd95e1e6eae6b/docs/research/pr110-envelope/PERSISTENT-PREFIX.md).
