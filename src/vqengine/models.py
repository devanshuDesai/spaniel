"""The models of the project, with the license that each one must have.

The revision of each model is fixed in the lock file, not here.
"""
ALLOWED_LICENSES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc", "zlib", "psf-2.0", "mpl-2.0",
                    "cc-by-4.0", "cc0-1.0", "unlicense"}

# `upstream` is the code repository of the authors. Its license file was read in full on 2026-12-16
# (see docs/licenses.md): each one is the standard Apache License 2.0 text with no added clause.
MODELS = {
    "decision": {"repo": "Qwen/Qwen3-VL-4B-Instruct", "role": "Decision model", "expected_license": "apache-2.0",
                 "upstream": "github.com/QwenLM/Qwen3-VL"},
    "decision_small": {"repo": "Qwen/Qwen3-VL-2B-Instruct", "role": "Decision model for a GPU that is too slow for the default one",
                       "expected_license": "apache-2.0", "upstream": "github.com/QwenLM/Qwen3-VL"},
    "heatmap": {"repo": "google/tipsv2-b14", "role": "Heatmap encoder", "expected_license": "apache-2.0",
                "upstream": "github.com/google-deepmind/tips"},
    "detector": {"repo": "omlab/omdet-turbo-swin-tiny-hf", "role": "Detector", "expected_license": "apache-2.0",
                 "upstream": "github.com/om-ai-lab/OmDet"},
    "tracker": {"repo": "yonigozlan/EdgeTAM-hf", "role": "Tracker", "expected_license": "apache-2.0",
                "upstream": "github.com/facebookresearch/EdgeTAM"},
}
DECISION = MODELS["decision"]["repo"].split("/")[1]            # the folder of the default decision model in `models/`
UPSTREAM_LICENSE_READ = "2026-12-16: the license file of the upstream repository is the standard Apache License 2.0 text"

# Available in --help even when the engine extra is absent. Keep in sync with low_bit.PLANS.
LOW_BIT_MODES = ("16", "fp8", "fp4", "fp4_text", "fp4_text_fp8_vision", "fp4_mlp_fp8_rest")

PACKAGES = ["torch", "torchvision", "transformers", "timm", "tokenizers", "safetensors", "huggingface_hub", "numpy", "pillow"]
