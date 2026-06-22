# Fine-Tuning Large Language Models

## Full Fine-Tuning
Updates ALL parameters of the model during training. This approach offers maximum expressiveness and ability to adapt the model to new domains or tasks. However, it requires significant compute and memory — for a 7B parameter model, you need at minimum 28GB of GPU memory just for model weights in FP32, plus optimizer states.

Pros: Maximum expressiveness, best task performance when data is sufficient.
Cons: Catastrophic forgetting of pre-trained knowledge, high computational cost, requires storing a full copy of model weights per task, risk of overfitting on small datasets.

Full fine-tuning is most appropriate when you have large amounts of task-specific data (>100k examples) and computational resources, or when the target domain is significantly different from the pre-training distribution.

## LoRA (Low-Rank Adaptation)
Freezes the original pre-trained weights and adds small trainable rank-decomposition matrices (A and B) to specific layers. Instead of updating a weight matrix W directly, LoRA learns a low-rank update: W' = W + BA, where B is d×r and A is r×d, with rank r << d.

Typically adds only 0.1-1% new parameters compared to the full model. Memory efficient — only the small LoRA matrices need gradient computation and optimizer states. Multiple LoRA adapters can be trained for different tasks and swapped at inference time.

Key hyperparameters: rank r (typically 4-64), alpha scaling factor, target modules (usually attention Q/V projections). Higher rank provides more capacity but increases parameters and compute.

LoRA achieves comparable performance to full fine-tuning on many tasks while using a fraction of the compute. It is the recommended approach for most fine-tuning scenarios with limited resources.

## QLoRA (Quantized LoRA)
Combines 4-bit NormalFloat quantization with LoRA adapters. The base model is quantized to 4-bit precision (reducing memory by ~4x), while LoRA adapters are trained in BF16/FP16 precision. This enables fine-tuning of 65B+ parameter models on a single 48GB GPU.

Key innovations: 4-bit NormalFloat (NF4) data type, double quantization for quantization constants, paged optimizers for memory spikes. QLoRA achieves performance comparable to full 16-bit fine-tuning while dramatically reducing memory requirements.

## Adapter Methods
Adapters insert small trainable modules between transformer layers. Unlike LoRA which modifies existing weights, adapters add new sequential layers. Common variants include bottleneck adapters (Houlsby et al.), parallel adapters, and prefix tuning.

## When to Choose Which Method

| Scenario | Recommended Approach |
|----------|---------------------|
| Unlimited compute, large dataset | Full Fine-Tuning |
| Limited GPU memory, good dataset | LoRA (r=16-64) |
| Very limited resources (single consumer GPU) | QLoRA |
| Multiple tasks, need task switching | LoRA (swap adapters) |
| Very small dataset (<1000 examples) | LoRA with low rank (r=4-8) |
| Production serving, minimize latency | LoRA merged into base weights |
