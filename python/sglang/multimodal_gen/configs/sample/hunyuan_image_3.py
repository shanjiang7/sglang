# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from sglang.multimodal_gen.configs.sample.base import SamplingParams

@dataclass
class HunyuanImage3SamplingParams(SamplingParams):
    """Sampling parameters for Hunyuan Image 3."""
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    # Add other params if needed, e.g. embedded_cfg_scale if supported
