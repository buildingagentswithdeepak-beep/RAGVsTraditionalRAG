# Transformer Architecture

## Self-Attention Mechanism
Self-attention allows each token in a sequence to attend to every other token. This mechanism computes attention weights that determine how much focus each token should place on other tokens in the sequence.

The attention score is computed as: Attention(Q,K,V) = softmax(QK^T / √d_k)V

Where Q (Query), K (Key), and V (Value) are linear projections of the input embeddings. The scaling factor √d_k prevents the dot products from growing too large, which would push the softmax into regions with extremely small gradients.

Self-attention has O(n²) complexity with respect to sequence length, making it computationally expensive for very long sequences. Various efficient attention mechanisms like sparse attention, linear attention, and flash attention have been proposed to address this.

## Positional Encoding
Since transformers have no inherent notion of order (unlike RNNs), positional encodings are added to input embeddings to inject sequence position information. The original transformer uses sinusoidal positional encodings with different frequencies for each dimension.

Modern approaches include learned positional embeddings (BERT, GPT), rotary positional embeddings (RoPE, used in LLaMA), and ALiBi (Attention with Linear Biases). RoPE encodes position through rotation of query and key vectors, enabling better length generalization.

## Multi-Head Attention
Instead of performing a single attention function, multi-head attention runs h parallel attention heads, each with their own learned projection matrices. The outputs are concatenated and projected through a final linear layer.

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. Typical configurations use 8-16 heads for base models and 32-64 heads for large models.

## Feed-Forward Network
Each transformer layer includes a position-wise feed-forward network (FFN) applied to each position independently. The FFN typically consists of two linear transformations with a non-linear activation (GELU or SiLU) in between.

The hidden dimension of the FFN is usually 4x the model dimension. Variants like GLU (Gated Linear Unit) and SwiGLU have shown improved performance in modern architectures like LLaMA and PaLM.

## Layer Normalization
Transformer layers use layer normalization to stabilize training. Pre-norm (applying LayerNorm before attention/FFN) has become standard in modern LLMs as it improves training stability, while post-norm (original transformer) requires careful learning rate warmup.

## Encoder-Decoder vs Decoder-Only
The original transformer uses an encoder-decoder architecture (used in T5, BART). Modern LLMs predominantly use decoder-only architectures (GPT, LLaMA, Mistral) with causal attention masking, which prevents tokens from attending to future positions.
