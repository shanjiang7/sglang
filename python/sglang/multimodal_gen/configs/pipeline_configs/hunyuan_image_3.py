# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from diffusers.image_processor import VaeImageProcessor
from sglang.multimodal_gen.configs.models import DiTConfig, VAEConfig
from sglang.multimodal_gen.configs.models.dits.hunyuan_image_3 import HunyuanImage3DitConfig
from sglang.multimodal_gen.configs.models.vaes.hunyuan_image_3 import HunyuanImage3VAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ImagePipelineConfig,
    ModelTaskType,
    SamplingParams,
)

@dataclass
class HunyuanImage3PipelineConfig(ImagePipelineConfig):
    """Configuration for Hunyuan Image 3 pipeline."""
    
    should_use_guidance: bool = True
    task_type: ModelTaskType = ModelTaskType.T2I

    # DiT Config
    dit_config: DiTConfig = field(default_factory=HunyuanImage3DitConfig)
    
    # VAE Config
    vae_config: VAEConfig = field(default_factory=HunyuanImage3VAEConfig)
    
    # Precision
    dit_precision: str = "bf16"
    vae_precision: str = "fp16" # VAE usually runs better in fp16/fp32

    # The text encoding happens inside the model/pipeline logic with its own tokenizer
    text_encoder_configs: tuple = ()

    def __post_init__(self):
        self.vae_scale_factor = self.vae_config.get_vae_scale_factor()
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def prepare_latent_shape(self, batch, batch_size, num_frames):
        # Default VAE scale factor for HunyuanImage3 is 16
        vae_scale_factor = 16 
        if hasattr(self.dit_config, "vae_downsample_factor"):
            factor = self.dit_config.vae_downsample_factor
            if isinstance(factor, (list, tuple)):
                vae_scale_factor = factor[0]
            else:
                vae_scale_factor = factor
        
        height = batch.height // vae_scale_factor
        width = batch.width // vae_scale_factor
        
        num_channels_latents = 4 
        if hasattr(self.dit_config, "in_channels"):
             num_channels_latents = self.dit_config.in_channels
        
        shape = (batch_size, num_channels_latents, height, width)
        return shape

    def maybe_pack_latents(self, latents, batch_size, batch):
        # Flatten for DiT Input if needed. 
        return latents

    def get_decode_scale_and_shift(self, device, dtype, vae):
        # Standard VAE scaling
        scaling_factor = 0.18215 # Default SD VAE scale
        if hasattr(vae.config, "scaling_factor"):
             scaling_factor = vae.config.scaling_factor
             
        scaling_factor = torch.tensor(scaling_factor, device=device, dtype=dtype)
        shift_factor = torch.tensor(0.0, device=device, dtype=dtype)
        
        if hasattr(vae.config, "shift_factor") and vae.config.shift_factor is not None:
             shift_factor = torch.tensor(vae.config.shift_factor, device=device, dtype=dtype)
             
        return 1.0 / scaling_factor, -shift_factor

    def prepare_pos_cond_kwargs(self, batch, device, rotary_emb, dtype):
         return {}
         
    def prepare_neg_cond_kwargs(self, batch, device, rotary_emb, dtype):
         return {}
