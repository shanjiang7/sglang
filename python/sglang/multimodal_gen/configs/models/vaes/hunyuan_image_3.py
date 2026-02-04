from dataclasses import dataclass, field

import torch
from sglang.multimodal_gen.configs.models.vaes.base import VAEArchConfig, VAEConfig

@dataclass
class HunyuanImage3VAEArchConfig(VAEArchConfig):
    # Hunyuan Image 3 VAE specifics
    # Based on reference config: vae_downsample_factor=(16, 16)
    # This implies a spatial compression ratio of 16.
    
    # Scale factor matches the downsample ratio (spatial compression).
    vae_scale_factor: int = 16
    
    # Latent channels for the VAE bottleneck. 
    latent_channels: int = 4 
    
    # Standard VAE params
    in_channels: int = 3
    out_channels: int = 3
    
    latents_mean: tuple[float, ...] | None = None
    latents_std: tuple[float, ...] | None = None
    shift_factor: float | None = None
    scaling_factor: float = 0.18215

@dataclass
class HunyuanImage3VAEConfig(VAEConfig):
    arch_config: HunyuanImage3VAEArchConfig = field(default_factory=HunyuanImage3VAEArchConfig)
    
    def get_vae_scale_factor(self):
        return self.arch_config.vae_scale_factor
