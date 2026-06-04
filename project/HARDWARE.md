# Hardware Reference

## GPU (A100 Pod on Intel K8s cluster)
- Model: NVIDIA A100-SXM4-80GB
- VRAM: 80 GB
- Memory Bandwidth: ~2039 GB/s
- CUDA Cores: 6912
- Tensor Cores: 432 (FP16/BF16 acceleration)

## What This Means for Inference

This is a data center beast. You can run practically anything:

| Model | Q4 Size | Fits in VRAM? | Theoretical decode tok/s |
|-------|---------|---------------|--------------------------|
| 3B Q4 | ~1.8 GB | Easily | ~1100 tok/s |
| 7B Q4 | ~4 GB | Easily | ~500 tok/s |
| 7B FP16 | ~14 GB | Easily | ~145 tok/s |
| 13B Q4 | ~7 GB | Easily | ~290 tok/s |
| 70B Q4 | ~40 GB | Yes! | ~50 tok/s |
| 70B FP16 | ~140 GB | No (needs multi-GPU) | N/A |

Theoretical = model_size / bandwidth. Real-world is ~50-70% of theoretical.

## Pod Setup (Quick Reference)

```powershell
# Create pod
kubectl --kubeconfig "$env:USERPROFILE\.kube\config-gpu" create -f "$env:USERPROFILE\OneDrive - Intel Corporation\Desktop\a100_x1.txt"

# Shell into pod
kubectl --kubeconfig "$env:USERPROFILE\.kube\config-gpu" exec -it nitinsin-a100-x1 -n habana -- bash

# Delete pod when done
kubectl --kubeconfig "$env:USERPROFILE\.kube\config-gpu" delete pod nitinsin-a100-x1 -n habana
```

## Inside the Pod

```bash
# Set proxy (required for internet)
export http_proxy=http://proxy-dmz.intel.com:912
export https_proxy=http://proxy-dmz.intel.com:912
export HTTP_PROXY=http://proxy-dmz.intel.com:912
export HTTPS_PROXY=http://proxy-dmz.intel.com:912

# Check GPU
nvidia-smi

# Pod image already has: vLLM, Python, CUDA
# vLLM is pre-installed on the pod image
```

## Key Insight for This Hardware

With 80 GB VRAM and 2 TB/s bandwidth, model size is NOT your constraint.
You can experiment with:
- Different quantizations of the SAME model and compare quality vs speed
- Running full FP16 vs Q4 and actually measuring the quality difference
- Loading 70B models that consumer hardware can't touch
- Observing GPU utilization during prefill vs decode

## Monitoring

```bash
# GPU utilization, VRAM, temperature (run in separate terminal)
watch -n 1 nvidia-smi

# Detailed GPU memory breakdown
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv -l 1
```
