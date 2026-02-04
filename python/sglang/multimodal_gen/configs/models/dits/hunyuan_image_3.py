from dataclasses import dataclass, field
from typing import List, Union

from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig, DiTConfig

@dataclass
class HunyuanImage3ArchConfig(DiTArchConfig):
    # Core Architecture Params
    vocab_size: int = 290943
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    attention_head_dim: int | None = None
    max_position_embeddings: int = 2048
    
    # Activation & Norm
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-5
    
    # Factors & Embedding
    patch_size: int = 1
    # Latent channels input to the DiT. Standard Hunyuan/SDXL VAE uses 4 channels.
    in_channels: int = 4 
    
    # Additional Hunyuan Specifics
    image_base_size: int = 1024
    rope_theta: float = 10000.0
    
    def __post_init__(self):
        super().__post_init__()
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.attention_head_dim is None:
             self.attention_head_dim = self.hidden_size // self.num_attention_heads

@dataclass
class HunyuanImage3DitConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=HunyuanImage3ArchConfig)
    prefix: str = "hunyuan_image_3"
