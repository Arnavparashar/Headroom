"""Download the real config.json fixtures once: python -m tests.fetch_fixtures

Existing files are left alone. Gated repos need HF_TOKEN from an account that
has accepted the model licence.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv(Path(__file__).parent.parent / ".env")

FIXTURES = Path(__file__).parent / "fixtures"

REPOS = {
    "llama3_8b": "meta-llama/Meta-Llama-3-8B",
    "llama3.1_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "gemma3_4b": "google/gemma-3-4b-it",
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen3_0.6b": "Qwen/Qwen3-0.6B",
    "qwen3_30b_a3b": "Qwen/Qwen3-30B-A3B",
    "gpt_oss_20b": "openai/gpt-oss-20b",
    "mistral_7b_v0.1": "mistralai/Mistral-7B-v0.1",
    "deepseek_v3": "deepseek-ai/DeepSeek-V3",
    "deepseek_v3.2": "deepseek-ai/DeepSeek-V3.2",
    "qwen2.5_7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen3_next_80b": "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "mixtral_8x7b": "mistralai/Mixtral-8x7B-v0.1",
    "jamba": "ai21labs/AI21-Jamba-Mini-1.5",
    "gpt2": "openai-community/gpt2",
    "opt_125m": "facebook/opt-125m",
    # Phase 9 Tier A families
    "granite_3_0_8b": "ibm-granite/granite-3.0-8b-instruct",
    "granitemoe_3b_a800m": "ibm-granite/granite-3.0-3b-a800m-instruct",
    "olmo_1b": "allenai/OLMo-1B-hf",
    "olmo2_32b": "allenai/OLMo-2-0325-32B",
    "olmo3_7b": "allenai/Olmo-3-1025-7B",
    "olmoe_1b_7b": "allenai/OLMoE-1B-7B-0924",
    "flex_olmo_bar_2x7b": "allenai/BAR-2x7B-Base",
    "phi_2": "microsoft/phi-2",
    "phi3_mini_4k": "microsoft/Phi-3-mini-4k-instruct",
    "phimoe_3_5": "microsoft/Phi-3.5-MoE-instruct",
    "qwen2_moe_a2_7b": "Qwen/Qwen1.5-MoE-A2.7B",
    "glm_4_9b_chat_hf": "zai-org/glm-4-9b-chat-hf",
    "glm4_9b_0414": "zai-org/GLM-4-9B-0414",
    "glm4_5_air": "zai-org/GLM-4.5-Air",
    "deepseek_v2_lite": "deepseek-ai/DeepSeek-V2-Lite",
    "falcon_7b": "tiiuae/falcon-7b",
    "falcon_40b": "tiiuae/falcon-40b",
    "smollm3_3b": "HuggingFaceTB/SmolLM3-3B",
    "lfm3_1_7b": "LiquidAI/LFM3-1.7B-Base",
    # Tier B families (approved 2026-12-15)
    "qwen2_vl_7b": "Qwen/Qwen2-VL-7B-Instruct",
    "qwen2_5_vl_7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3_vl_8b": "Qwen/Qwen3-VL-8B-Instruct",
    "qwen3_vl_235b_a22b": "Qwen/Qwen3-VL-235B-A22B-Thinking",
    "granite_4_0_h_micro": "ibm-granite/granite-4.0-h-micro",
    "granite_4_0_h_small": "ibm-granite/granite-4.0-h-small",
    "nemotron_nas_super_49b": "nvidia/Llama-3_3-Nemotron-Super-49B-v1",
    "nemotron_nas_51b": "nvidia/Llama-3_1-Nemotron-51B-Instruct",
    "nemotron_nas_ultra_253b": "nvidia/Llama-3_1-Nemotron-Ultra-253B-v1",
    "falcon_h1_7b": "tiiuae/Falcon-H1-7B-Instruct",
    "falcon_h1_tiny_90m": "tiiuae/Falcon-H1-Tiny-90M-Instruct",
    # Phase 9 families
    "lfm2_1_2b": "LiquidAI/LFM2-1.2B",
    "lfm2_8b_a1b": "LiquidAI/LFM2-8B-A1B",
    "lfm2_vl_1_6b": "LiquidAI/LFM2-VL-1.6B",
    "nemotron3_ultra_550b": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    # Phase 7 families
    "qwen3_5_27b": "Qwen/Qwen3.5-27B",
    "qwen3_5_35b_a3b": "Qwen/Qwen3.5-35B-A3B",
    "gemma4_26b_a4b": "google/gemma-4-26B-A4B-it",
    "gemma4_e2b": "google/gemma-4-e2b-it",
    "glm4_7_flash": "zai-org/GLM-4.7-Flash",
    "glm5": "zai-org/GLM-5",
    "glm5_2": "zai-org/GLM-5.2",
    "nemotron3_nano_30b": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nemotron3_super_120b": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    "deepseek_v4_flash": "deepseek-ai/DeepSeek-V4-Flash",
}


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    token = os.environ.get("HF_TOKEN") or False
    for name, repo_id in REPOS.items():
        target = FIXTURES / f"{name}.json"
        if target.exists():
            continue
        try:
            source = hf_hub_download(repo_id, "config.json", token=token)
        except Exception as error:
            print(f"MISSING {name} ({repo_id}): {type(error).__name__}")
            continue
        target.write_bytes(Path(source).read_bytes())
        print(f"saved   {name} ({repo_id})")


if __name__ == "__main__":
    main()
