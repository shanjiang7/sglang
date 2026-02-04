import torch
from sglang.multimodal_gen.runtime.pipelines_core.stages.base_stage import PipelineStageBuilder
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

class HunyuanTokenizationStage(PipelineStageBuilder):
    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer

    def run(self, batch: Req, server_args):

        prompts = batch.prompts
        
        if self.tokenizer:
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
            batch.input_ids = inputs.input_ids
            batch.attention_mask = inputs.attention_mask
            
        return batch

class HunyuanConditioningStage(PipelineStageBuilder):
    def run(self, batch: Req, server_args):
        # Placeholder for any conditioning prep (e.g. style embeddings, etc.)
        return batch

class HunyuanDenoisingStage(PipelineStageBuilder):
    def __init__(self, transformer, scheduler, vae, pipeline):
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler
        self.vae = vae
        self.pipeline = pipeline

    def run(self, batch: Req, server_args):
        
        latents = batch.latents
        timesteps = batch.timesteps
        
        # TODO: Implement step invocation matching `HunyuanImage3Pipeline.__call__` loop
        # noise_pred = self.transformer(input_ids=..., images=latents, timesteps=...)
        # latents = self.scheduler.step(noise_pred, timesteps, latents)
        
        batch.latents = latents
        return batch
