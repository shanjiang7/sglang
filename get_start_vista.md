# SGLang on TACC (Apptainer) — Setup Notes
Only for TACC Vista user
This document describes how we set up **SGLang for development** on **TACC / GH200 (aarch64)** using **Apptainer** (instead of Docker), and records the **exact PyTorch version combination that works**.

The goal is **reproducibility**, not a single-click script.

---

## 0. Environment Assumptions

- Platform: **Linux / aarch64** (GH200 / H100-class GPUs)
- No Docker runtime on nodes
- Container runtime: **Apptainer**
- CUDA version provided by system: **CUDA 12.9**

```
idev -p gh-dev -t 2:00:00
```

---

## 1. Load Required TACC Modules

On TACC systems, load the compiler and Apptainer runtime:

```bash
module load gcc
module load tacc-apptainer
```
## 2. Pull the SGLang Dev Image (Docker → Apptainer)
```
apptainer pull sglang_dev.sif docker://lmsysorg/sglang:dev
```

## 3. Enter the Container with
```
apptainer shell --nv \
  --bind /path/to/your/sglang/repo \
  sglang_dev.sif
```
if you see VSCode-related prompt errors such as:
```
__vsc_prompt_cmd_original: command not found
```
try to fix them inside container 
```
unset PROMPT_COMMAND
unset VSCODE_SHELL_INTEGRATION
exec bash --noprofile --norc
```

## 4. Python Virtual Environment (venv)
```
cd /path/to/sglang
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

## 5. Install SGLang
```
pip install -e ./python
```

## 6. Fix PyTorch and Triton
Usually, the installed packages from previous steps are incompatible to sglang 0.5.8
try this:

```
# remeber to uninstall exisiting version
pip uninstall -y torch torchvision torchaudio

# then install
pip install \
  torch==2.9.1+cu129 \
  torchaudio==2.9.1 \
  torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu129
```


## 7. Sanity check
```
python -c "import platform; print(platform.machine())"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "import sglang; print('sglang import OK')"
```
```
python -m sglang.launch_server --help
# launch a model 
python -m sglang.launch_server --model-path facebook/opt-125m --port 30000
```

