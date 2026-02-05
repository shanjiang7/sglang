# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.models.vaes.dac import DacVAEConfig
from sglang.multimodal_gen.configs.models.vaes.hunyuanvae import (
    HunyuanVAEConfig,
    HunyuanVideo1_5VAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.wanvae import WanVAEConfig

__all__ = [
    "DacVAEConfig",
    "HunyuanVAEConfig",
    "HunyuanVideo1_5VAEConfig",
    "WanVAEConfig",
]
