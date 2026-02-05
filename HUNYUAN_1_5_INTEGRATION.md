# HunyuanVideo 1.5 Integration Notes

This document records the changes made to integrate **HunyuanVideo 1.5 (Distilled 1080p)** into the SGLang framework.


## Added Code & Configuration

### A. DiT Configuration
*   **File**: `python/sglang/multimodal_gen/configs/models/dits/hunyuanvideo.py`
*   **Added Classes**: `HunyuanVideo1_5ArchConfig`, `HunyuanVideo1_5Config`.
*   **Details**:
    *   Inherits from standard `HunyuanVideoArchConfig`.
    *   Sets `num_single_layers = 0` (key architectural change in 1.5).
    *   Sets `hidden_size = 2048`, `in_channels = 98`.
*   **Source**: [HuggingFace - Transformer Config](https://huggingface.co/tencent/HunyuanVideo-1.5/resolve/main/transformer/1080p_sr_distilled/config.json)

### B. VAE Configuration
*   **File**: `python/sglang/multimodal_gen/configs/models/vaes/hunyuanvae.py`
*   **Added Classes**: `HunyuanVideo1_5VAEArchConfig`, `HunyuanVideo1_5VAEConfig`.
*   **Details**:
    *   Moved from temporary file `hunyuan_video.py` to consolidate with `hunyuanvae.py`.
    *   Configures VAE with `scaling_factor = 1.03682` and specific channel definitions.
*   **Source**: [HuggingFace - VAE Config](https://huggingface.co/tencent/HunyuanVideo-1.5/resolve/main/vae/config.json)

### C. Pipeline & Parameter Configuration
*   **Pipeline Config**: `python/sglang/multimodal_gen/configs/pipeline_configs/hunyuan.py`
    *   Added `Hunyuan1_5Config`.
    *   Sets `flow_shift = 7.0` (critical for 1.5 scheduler).
*   **Sampling Params**: `python/sglang/multimodal_gen/configs/sample/hunyuan.py`
    *   Added `Hunyuan1_5SamplingParams`.
    *   Default `num_inference_steps = 30`.
    *   Default `guidance_scale = 6.0`.
*   **Source**: [HuggingFace - Main Config](https://huggingface.co/tencent/HunyuanVideo-1.5/resolve/main/config.json)

### D. Runtime Pipeline
*   **File**: `python/sglang/multimodal_gen/runtime/pipelines/hunyuan_pipeline.py`
*   **Added Class**: `HunyuanVideo1_5Pipeline`.
*   **Details**: Inherits directly from `HunyuanVideoPipeline` as the execution flow is identical.

### E. Registry
*   **File**: `python/sglang/multimodal_gen/registry.py`
*   **Changes**:
    *   Registered `hunyuanvideo-community/HunyuanVideo-1.5-Distilled-1080p`.
    *   Added auto-detection for paths containing "hunyuan" and "1.5".
    *   Removed legacy `HunyuanImage3` registrations.
