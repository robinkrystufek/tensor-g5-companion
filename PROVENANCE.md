# Source and dependency provenance

The Pixel-qualified executable was built from companion revision [`05706ea2ecd77475c441336c3e1c762e39463f7d`](https://github.com/robinkrystufek/tensor-g5-companion/tree/05706ea2ecd77475c441336c3e1c762e39463f7d). The C++ sources and build script are identical at the release tag. Four compact local prefill programs use signed 640-slot views. The 4,096-slot absolute history remains available for decoding, prefix reuse and eviction replay. The model repository documents the measurements and attribution for the weights, tokenizer and assistant. [Model repository](https://huggingface.co/robinkrystufek/forge-e4b-tpu).

| Input | Bytes | SHA-256 |
| --- | ---: | --- |
| `gemma-4-E4B-it-INT8-PLE-G5.litertlm` | 4,618,505,088 | `12fd85b14577fd3648ce2a2ee93c5d62acb44dc90b9584b028ab993970625efb` |
| `gemma-g5` | 609,064 | `2ca52e3d7ba70c7c331d28ba54c30e309a7ccfbbb96bf76b238c2defada371d5` |
| `liblitertlm_jni.so` | 59,864,960 | `234c0c83295f1b9236ebd8e9e33de726b4dda4d30ab83756115cdbe527e877d3` |
| `libGemmaModelConstraintProvider.so` | 19,415,656 | `c7c7188b831ae75fcc7ec6fe613118365b311995805423a4ca265372f07f4783` |

The separately built JNI library uses the LiteRT-LM project's Apache 2.0 license. Its source and dependency provenance accompany its [JNI release](https://github.com/robinkrystufek/litert-lm-tensor-g5/releases/tag/v0.20.2-g5.1). Google supplies the arm64 constraint provider at [the pinned upstream revision](https://github.com/google-ai-edge/LiteRT-LM/tree/5a1cfa11ddc9c46c81a9641224ab4204c1ae8f83/prebuilt/android_arm64). The phone supplies the Tensor runtime.

The companion executor and host tools are original companion-project code. This release adds no license grant for that code. The adjacent JNI and upstream dependencies retain their own licenses.
