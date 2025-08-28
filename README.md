# Fine-tune LLMs with GRPO 🚀

YouTube Channel: [Ai_Ml_Engineer936](https://www.youtube.com/@Ai_Ml_Engineer936)  

<img src="assests/Youtube.png" width="400"/>

List of Unsloth Notebooks: [Unsloth Docs](https://docs.unsloth.ai/get-started/unsloth-notebooks)

<img src="assests/OIP.webp" width="400"/>  
<img src="assests\OIP (1).webp" width="400"/>  

---

## 🖥️ Environment Setup (Windows)

Setting up the environment for this notebook depends heavily on your PC configuration. Follow these steps carefully to ensure a smooth setup.

---

### 1️⃣ Python Version
Unsloth supports only:

```text
Python 3.10, 3.11, or 3.12


## Environement set-up (Windows)

Setting up the environment for this notebook depends heavily on you PC configuration:

First, Unsloth only supports `python=3.10, 3.11, 3.12`
Then the environment setup is different depending on whether you have conda or not (refer to [unsloth docs](https://docs.unsloth.ai/get-started/installing-+-updating)).
1. You need to download the CUDA Toolkit version that is supported by your GPU.
2. Based on the cuda version you have, you need then to install the required libraries with the correct versions.

**Note:** If you're on windows and you want to use vLLM for fast inference. You need then to work with WSL and you can then follow the Linux installation from the [unsloth docs](https://docs.unsloth.ai/get-started/installing-+-updating).


```
conda create --name unsloth_env  python=3.11
### PyTorch 2.5.1 + CUDA 12.4 (runtime included in wheels)
!pip install torch==2.5.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124


### xFormers compatible with Torch 2.5.1 (use cu124 build)
!pip install -U xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
### Triton (Windows wheel for PyTorch kernels)
!pip install https://github.com/woct0rdho/triton-windows/releases/download/v3.1.0-windows.post9/triton-3.1.0-cp311-cp311-win_amd64.whl

### Unsloth (fast finetuning patches)
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

### Hugging Face ecosystem deps (no-deps so they don’t conflict with Unsloth patches)
!pip install --no-deps peft accelerate bitsandbytes

### TRL (specific commit for stability)
!pip install git+https://github.com/huggingface/trl.git@e95f9fb74a3c3647b86f251b7e230ec51c64b72b
 
!pip install https://github.com/woct0rdho/triton-windows/releases/download/v3.1.0-windows.post9/triton-3.1.0-cp311-cp311-win_amd64.whl

### Unsloth (fast finetuning patches)
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

### Hugging Face ecosystem deps (no-deps so they don’t conflict with Unsloth patches)
!pip install --no-deps peft accelerate bitsandbytes

### TRL (specific commit for stability)
!pip install git+https://github.com/huggingface/trl.git@e95f9fb74a3c3647b86f251b7e230ec51c64b72b

### Diffusers + Transformers (with Torch support)
!pip install diffusers[torch] transformers


<img src="assests/tracking.png" width="400"/>  



# 📊 GRPO Training Results

## 📌 Overview
This section summarizes the training metrics for our model **`iconic-cherry-2`**, fine-tuned using **Group Relative Policy Optimization (GRPO)** — a reinforcement learning method designed to align language models with human preferences.

## 📈 Training Metrics Analysis

### 🎯 Reward Functions
The training optimized multiple reward components simultaneously:

- **Strict Format Reward**  
  📈 Improvement: `0 → ~0.15`  
  ✅ The model steadily learned to adhere to strict formatting rules.

- **Soft Format Reward**  
  📉 Stable around `0`  
  🔹 Indicates the model was already well-calibrated for lenient formatting.

- **Instruction Following Reward**  
  📈 Growth: `~0.02 → ~0.35`  
  ✅ Significant improvement in following instructions accurately.

- **Count Reward**  
  📈 Jump at step ~150 → Stabilized at `~0.42`  
  ✅ Shows improved handling of **quantitative reasoning & enumeration** tasks.

- **Correctness Reward**  
  📈 Gradual increase: `~0.1 → ~1.1`  
  ✅ Substantial gain in **factual accuracy and correctness**.

### ⚖️ Training Stability
- **Reward Standard Deviation**:  
  Started at `~0.3` → stabilized between `0.6 - 0.8`.  
  🔹 Indicates **consistent yet varied reward signals**, avoiding collapse or instability.

---

## 🔑 Key Observations
1. **Progressive Learning** → Clear improvement across all reward metrics.  
2. **Multi-Objective Success** → Gains in **formatting, instruction-following, and correctness** simultaneously.  
3. **Stable Training** → Balanced optimization with no excessive variance.  
4. **Convergence** → Most metrics plateau after **~200–250 steps**, showing stable policy optimization.

---

## ⚙️ Training Configuration
- **Training Steps**: ~350 global steps  
- **Model**: `iconic-cherry-2`  
- **Method**: **Group Relative Policy Optimization (GRPO)**  
- **Objective**: Multi-objective reward maximization  

---

<img src="assests/After_training.png" width="400"/>

✅ This run demonstrates **successful GRPO fine-tuning**:  
The model shows **substantial improvements** in **instruction following, formatting compliance, and factual correctness**, all while maintaining **training stability**. 🚀