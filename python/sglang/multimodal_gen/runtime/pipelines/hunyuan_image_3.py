# SPDX-License-Identifier: Apache-2.0

from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    ConditioningStage,
    DecodingStage,
    DenoisingStage,
    InputValidationStage,
    LatentPreparationStage,
    TextEncodingStage,
)


from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

from sglang.multimodal_gen.runtime.models.model_stages.hunyuan_image_3 import (
    HunyuanConditioningStage,
    HunyuanDenoisingStage,
    HunyuanTokenizationStage,
)

class HunyuanImage3Pipeline(ComposedPipelineBase):
    pipeline_name = "HunyuanImage3Pipeline"

    _required_config_modules = [
        "transformer", 
        "vae", 
        "scheduler",
        "tokenizer",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        """Set up pipeline stages with proper dependency injection."""
        
        self.add_stage(
            stage_name="input_validation_stage", 
            stage=InputValidationStage()
        )

        # 2. Tokenization
        # Use custom stage to handle chat template application
        self.add_stage(
            stage_name="prompt_encoding_stage",
            stage=HunyuanTokenizationStage(
                tokenizer=self.get_module("tokenizer"),  
            ),
        )

        # 3. Conditioning
        self.add_stage(
            stage_name="conditioning_stage", 
            stage=HunyuanConditioningStage()
        )

        # 4. Latent Preparation
        # Handles VAE encoding (for I2I) or noise generation (T2I)
        self.add_stage(
            stage_name="latent_preparation_stage",
            stage=LatentPreparationStage(
                scheduler=self.get_module("scheduler"),
                transformer=self.get_module("transformer", None),
            ),
        )

        # 5. Denoising
        self.add_stage(
            stage_name="denoising_stage",
            stage=HunyuanDenoisingStage(
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
                vae=self.get_module("vae"),
                pipeline=self, 
            ),
        )

        # 6. Decoding
        # VAE decoding
        self.add_stage(
            stage_name="decoding_stage", 
            stage=DecodingStage(
                vae=self.get_module("vae")
            )
        )

EntryClass = HunyuanImage3Pipeline
