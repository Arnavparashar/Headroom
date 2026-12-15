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
