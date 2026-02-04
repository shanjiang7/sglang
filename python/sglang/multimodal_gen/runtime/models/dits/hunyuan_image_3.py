
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, Union, List

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from einops import rearrange

from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.configs.models.dits.hunyuan_image_3 import HunyuanImage3DitConfig

logger = init_logger(__name__)

# =======================================================
#     Helper Modules
# =======================================================

def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -torch.log(torch.tensor(max_period)) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=t.device)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        t_freq = timestep_embedding(t, self.frequency_embedding_size).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(t_freq)

class ResBlock(nn.Module):
    def __init__(self, in_channels, emb_channels, out_channels=None, dropout=0.0, up=False, down=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.updown = up or down

        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, self.out_channels, 3, padding=1),
        )
        
        if up:
            self.h_upd = nn.Upsample(scale_factor=2, mode="nearest")
            self.x_upd = nn.Upsample(scale_factor=2, mode="nearest")
        elif down:
            self.h_upd = nn.AvgPool2d(2, stride=2)
            self.x_upd = nn.AvgPool2d(2, stride=2)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels)
        )

        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1),
        )
        
        self.skip_connection = nn.Conv2d(in_channels, self.out_channels, 1) if in_channels != self.out_channels else nn.Identity()

    def forward(self, x, emb):
        # x: [B, C, H, W]
        if self.updown:
            h = self.in_layers[:-1](x)
            h = self.in_layers[-1](h) # conv
            h = self.h_upd(h)
            x = self.x_upd(x)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
            
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        # Using GroupNorm separate logic basically
        h = self.out_layers[0](h) * (1. + scale) + shift # Norm + Affine
        h = self.out_layers[1:](h) # Act + Dropout + Conv

        return self.skip_connection(x) + h

class UNetDown(nn.Module):
    def __init__(self, patch_size, in_channels, emb_channels, hidden_channels, out_channels):
        super().__init__()
        self.patch_size = patch_size
        self.initial_conv = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        
        self.blocks = nn.ModuleList()
        current_channels = hidden_channels
        
        # Patch size 1 -> 1 blocks
        # Patch size 2 -> 1 block (down)
        if patch_size == 1:
            self.blocks.append(ResBlock(current_channels, emb_channels, out_channels))
        else:
            for i in range(patch_size // 2):
                is_last = (i + 1) * 2 == patch_size
                block_out = out_channels if is_last else current_channels
                self.blocks.append(ResBlock(current_channels, emb_channels, block_out, down=True))
                # Note: Official code handles channels slightly differently but typically homogeneous hidden
                current_channels = block_out

    def forward(self, x, t):
        # x: [B, C, H, W]
        x = self.initial_conv(x)
        for block in self.blocks:
            x = block(x, t)
        
        # Flatten
        b, c, h, w = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x, h, w

class UNetUp(nn.Module):
    def __init__(self, patch_size, in_channels, emb_channels, hidden_channels, out_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        current_channels = in_channels # From Transformer Hidden
        
        # Logic: Upsample until original resolution
        if patch_size == 1:
            self.blocks.append(ResBlock(current_channels, emb_channels, hidden_channels))
        else:
           for i in range(patch_size // 2):
                self.blocks.append(ResBlock(current_channels, emb_channels, hidden_channels, up=True))

        self.final_conv = nn.Sequential(
            nn.GroupNorm(32, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1)
        )

    def forward(self, x, t, h, w):
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        for block in self.blocks:
            x = block(x, t)
        return self.final_conv(x)

# =======================================================
#     Core Transformer Layers
# =======================================================

class HunyuanImage3Attention(nn.Module):
    def __init__(self, config: HunyuanImage3DitConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        
        # Fused QKV projection.
        # Logic: qkv_proj -> split -> norm -> RoPE -> Attention
        
        # Projection size
        op_size = self.hidden_size * 3 
        if config.num_key_value_heads is None: config.num_key_value_heads = config.num_attention_heads
        
        self.num_kv = config.num_key_value_heads
        self.num_groups = self.num_heads // self.num_kv
        
        # Using ReplicatedLinear for TP support
        self.qkv_proj = ReplicatedLinear(self.hidden_size, (self.num_heads + 2 * self.num_kv) * self.head_dim, bias=False)
        self.o_proj = ReplicatedLinear(self.hidden_size, self.hidden_size, bias=False)
        
        self.query_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        
        self.attn = USPAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            dropout_rate=config.attention_dropout,
            causal=True,
            supported_attention_backends={AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA},
        )
        
    def forward(self, hidden_states, custom_pos_emb=None):
        bsz, q_len, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        qkv = qkv.view(bsz, q_len, self.num_kv, self.num_groups + 2, self.head_dim)
        
        q, k, v = torch.split(qkv, [self.num_groups, 1, 1], dim=3)
        q = q.reshape(bsz, q_len, self.num_heads, self.head_dim)
        k = k.reshape(bsz, q_len, self.num_kv, self.head_dim)
        v = v.reshape(bsz, q_len, self.num_kv, self.head_dim)
        
        q = self.query_layernorm(q)
        k = self.key_layernorm(k)
        
        # Apply RoPE
        if custom_pos_emb is not None:
             cos, sin = custom_pos_emb
             
             def rotate_half(x):
                 x1 = x[..., : x.shape[-1] // 2]
                 x2 = x[..., x.shape[-1] // 2 :]
                 return torch.cat((-x2, x1), dim=-1)
             
             q = (q * cos.unsqueeze(2)) + (rotate_half(q) * sin.unsqueeze(2))
             k = (k * cos.unsqueeze(2)) + (rotate_half(k) * sin.unsqueeze(2))
             
        out = self.attn(q, k, v)
        out = out.flatten(2)
        return self.o_proj(out)

class HunyuanImage3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = ReplicatedLinear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = ReplicatedLinear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = nn.SiLU()
    
    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.act(gate) * up)

class HunyuanImage3Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = HunyuanImage3Attention(config)
        self.mlp = HunyuanImage3MLP(config)
        self.norm1 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
    def forward(self, x, custom_pos_emb=None):
        x = x + self.self_attn(self.norm1(x), custom_pos_emb=custom_pos_emb)
        x = x + self.mlp(self.norm2(x))
        return x

class HunyuanImage3Transformer(CachableDiT):
    config_class = HunyuanImage3DitConfig
    
    def __init__(self, config: HunyuanImage3DitConfig):
        super().__init__(config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.vocab_size = config.vocab_size
        
        # 1. Embeddings
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # 2. Image Projection (UNetDown)
        latent_c = getattr(config, "latent_channels", 4) 
        patch_embed_dim = getattr(config, "patch_embed_hidden_dim", 1024)
        
        self.patch_embed = UNetDown(
            patch_size=config.patch_size,
            in_channels=latent_c,
            emb_channels=config.hidden_size,
            hidden_channels=patch_embed_dim,
            out_channels=config.hidden_size
        )
        self.time_embed = TimestepEmbedder(config.hidden_size)
        
        # 3. Main Backbone
        self.layers = nn.ModuleList([
            HunyuanImage3Block(config, i) for i in range(config.num_hidden_layers)
        ])
        
        # 4. Final Layers (Norm + Heads)
        self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = ReplicatedLinear(config.hidden_size, config.vocab_size, bias=False)
        
        self.final_layer = UNetUp(
            patch_size=config.patch_size,
            in_channels=config.hidden_size,
            emb_channels=config.hidden_size,
            hidden_channels=patch_embed_dim,
            out_channels=latent_c
        )
        self.time_embed_2 = TimestepEmbedder(config.hidden_size)

    def forward(
        self,
        input_ids,
        images=None,
        timesteps=None,
        custom_pos_emb=None, # (cos, sin) tuple
        mode="gen_text",
        image_mask=None,
        **kwargs
    ):
        x = self.wte(input_ids) # [B, L, D]
        
        # If gen_image, instantiate image tokens
        if mode == "gen_image" and images is not None:
             # Replace placeholder tokens with actual patch embeddings
             # t_emb for patch embed
             t_emb = self.time_embed(timesteps) # [B, D]
             img_emb, h, w = self.patch_embed(images, t_emb) # [B, L_img, D]
             
             # Scatter into x based on image_mask
             # HunyuanImage3 interleaves text and image tokens via placeholders in 'input_ids'.
             # We use 'image_mask' to identifying where to insert the image patch embeddings.
             
             # Flatten batch for scatter
             bsz, seq_len, dim = x.shape
             
             if image_mask is not None:
                 # Ensure proper mask structure
                 mask_flat = image_mask.view(-1).bool()
                 if mask_flat.any():
                     # Place flattened image embeddings into the positions marked by the mask
                     # self.patch_embed output is (B, L_img, D).
                     x[image_mask.bool()] = img_emb.reshape(-1, dim)
        
        # 2. Backbone
        for layer in self.layers:
            x = layer(x, custom_pos_emb=custom_pos_emb)
            
        x = self.norm_f(x)
        
        # 3. Output Head
        if mode == "gen_text":
            return self.lm_head(x)
        else:
            # Image Head (UNetUp) requires timestep again
            # Logic: Select only image tokens
            if image_mask is not None:
                 img_out = x[image_mask.bool()].reshape(images.shape[0], -1, self.hidden_size)
                 t_emb_2 = self.time_embed_2(timesteps)
                  # Need h, w from patch_embed step

                 if 'token_h' not in kwargs: kwargs['token_h'] = h
                 if 'token_w' not in kwargs: kwargs['token_w'] = w
                 
                 pred = self.final_layer(img_out, t_emb_2, kwargs['token_h'], kwargs['token_w'])
                 return {"diffusion_prediction": pred}
            return self.lm_head(x) # Fallback

EntryClass = HunyuanImage3Transformer
