# Licenses of the models, the data, and the packages

The code of this repository has the [Apache License 2.0](../LICENSE). The demo footage and font have separate licenses. This page lists the parts that you download. On December 16, 2026, we read the license files of the original code of the first five models. The license of their weights comes from the model cards. For the other parts, the tables show what each one declares. This is not legal advice.

## Models

`spaniel models` downloads the default models. `src/vqengine/models.lock.json` has the revision and the checksum of each file. `benchmarks/get_second_model.sh` gets the optional sixth model. `src/vqengine/models.py` has the list of permitted licenses.

| Use | Model | License on the model card | License file of the original code |
| --- | --- | --- | --- |
| Questions (default) | `Qwen/Qwen3-VL-4B-Instruct` | Apache-2.0 | [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL): Apache-2.0 |
| Questions (smaller) | `Qwen/Qwen3-VL-2B-Instruct` | Apache-2.0 | The same |
| Heatmaps and search | `google/tipsv2-b14` | Apache-2.0 | [google-deepmind/tips](https://github.com/google-deepmind/tips): Apache-2.0, and CC BY 4.0 for materials that are not software |
| Boxes | `omlab/omdet-turbo-swin-tiny-hf` | Apache-2.0 | [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet): Apache-2.0 |
| Tracks | `yonigozlan/EdgeTAM-hf`, a conversion of the original weights | Apache-2.0 | [facebookresearch/EdgeTAM](https://github.com/facebookresearch/EdgeTAM): Apache-2.0 |
| Confirms events (optional) | `OmniJev/OneJev1.6-4B` | Apache-2.0 | Runs in the server Flide, which declares Apache-2.0, MIT, and BSD-3-Clause |

- The model repositories have no license file of their own. The model card is the only statement about the weights.
- No license here covers the data that a model was trained on.
- The 4-bit and 8-bit modes download the kernels `flashrt/fp4-gemm` and `flashrt/fp8-gemm`: Apache-2.0.

## Packages

| Package | License that it declares |
| --- | --- |
| PyTorch | Apache-2.0, Apache-2.0 with the LLVM exception, BSD, MIT, BSL-1.0, ISC, and Zlib for its parts |
| NumPy | BSD-3-Clause, 0BSD, MIT, Zlib, and CC0-1.0 for its parts. The wheel has the runtime library of GCC, under GPL-3.0 with the exception that permits its use in a program with any license |
| torchvision | BSD-3-Clause |
| transformers, timm, tokenizers, safetensors, huggingface_hub, sentencepiece | Apache-2.0 |
| Pillow | MIT-CMU |
| protobuf | BSD-3-Clause |
| aiohttp (optional service) | Apache-2.0 and MIT |
| TypeScript and @types/node (build only) | Apache-2.0 and MIT respectively |
| ureq and serde_json (Rust client) | MIT or Apache-2.0 |
| Gson (Java client) | Apache-2.0 |
| libcurl and nlohmann/json (C++ client) | [curl license](https://curl.se/docs/copyright.html) and MIT respectively |

- **Two parts are not open source:** the NVIDIA driver, and the CUDA libraries that PyTorch installs. NVIDIA GPUs need them.
- **`ffmpeg` is a separate program that you install.** Its license is LGPL or GPL. This depends on the build. The project starts it as a command and does not contain it.

## Videos of the tests

The scripts in `benchmarks` and `evals` download these videos to your computer. They are not in the repository.

| Videos | License |
| --- | --- |
| [MEVA](https://mevadata.org) by Kitware Inc. and IARPA: the test video of the benchmarks, and the 24 hours of the search test | CC BY 4.0. The persons are actors |
| 48 short videos from Pexels, for the question set `evals/search/questions_new.py` | The Pexels license. It permits free use, but it is **not** an open license |
| Clips of two public data sets on Hugging Face, for `evals/trial` and `evals/search/questions.py` | Different. Some have no clear statement. Use them for your own test only |

`src/vqengine/low_bit_ranges` has numbers that we measured on the MEVA video.

## Demo footage

The [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos/tree/57978890822836f2b4743852f04f62fc511757e4) are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [License text](media/CC-BY-4.0.txt).

| Included clip | Source recording | Source interval |
| --- | --- | --- |
| `warehouse.mp4` | [worker-zone-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/57978890822836f2b4743852f04f62fc511757e4/worker-zone-detection.mp4) | 32–45 s |
| `parking.mp4` | [car-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/57978890822836f2b4743852f04f62fc511757e4/car-detection.mp4) | 13–21 s |
| `conveyor.mp4` | [fruit-and-vegetable-detection.mp4](https://github.com/intel-iot-devkit/sample-videos/blob/57978890822836f2b4743852f04f62fc511757e4/fruit-and-vegetable-detection.mp4) | 16–28 s |

We trimmed, muted, resampled and re-encoded these clips. The animated previews in the README and wiki use excerpts from these recordings with overlays, rounded crops and reduced frame rates. The Spaniel dog logo was created for this project with OpenAI image generation. The example viewer marks regions selected by the color filters. These recordings are separate from the project's accuracy and speed evaluations. Intel has no affiliation with Spaniel.

[Onboard review](../examples/start.html) references [FORMULA 1’s official YouTube recording](https://www.youtube.com/watch?v=o_g9IyVZNnU) in its original player or by direct link. No race footage is bundled, analyzed by the page or licensed under this project’s terms. [Sharing guidelines](https://www.formula1.com/en/toolbar/guidelines.html). This project is independent of Formula 1 and the FIA.

The playground screenshot uses the same warehouse recording, paused at 5.6 seconds before analysis. The previews and viewers use a subset of [Inter](https://github.com/rsms/inter), copyright 2020 The Inter Project Authors, under the [SIL Open Font License 1.1](media/OFL.txt).
