# Gradient Descent & Optimization

## Gradient Descent
An iterative optimization algorithm that updates parameters in the direction of steepest descent of the loss function. The basic update rule is: θ = θ - η∇L(θ), where η is the learning rate and ∇L(θ) is the gradient of the loss with respect to parameters.

Batch gradient descent computes the gradient over the entire dataset, which is computationally expensive for large datasets. The gradient provides a local linear approximation of the loss landscape, guiding parameters toward a minimum.

## Stochastic Gradient Descent (SGD)
Uses a randomly sampled mini-batch (typically 32-512 samples) to estimate the gradient. This introduces noise that can help escape shallow local minima and saddle points. The trade-off is between computational efficiency (smaller batches) and gradient estimate accuracy (larger batches).

SGD with momentum accumulates a velocity vector that dampens oscillations and accelerates convergence in consistent gradient directions. The update becomes: v = βv + ∇L(θ), θ = θ - ηv, where β is the momentum coefficient (typically 0.9).

## Learning Rate
Controls the step size of parameter updates. Too large → divergence or oscillation around minimum. Too small → extremely slow convergence and getting stuck in local minima.

Learning rate schedules adjust the rate during training:
- Step decay: Reduce by factor every N epochs
- Cosine annealing: Smooth cosine curve from max to min
- Warmup + decay: Linearly increase from 0, then decay (standard for transformers)
- One-cycle: Increase then decrease, often with momentum cycling

The optimal learning rate depends on model architecture, batch size, and data distribution. Common techniques for finding it include learning rate range tests and the "1cycle" policy.

## Adam Optimizer
Adaptive Moment Estimation (Adam) combines momentum (first moment) with RMSprop (second moment). Maintains per-parameter learning rates that adapt based on gradient history.

Update rules:
- m = β₁m + (1-β₁)∇L (first moment / mean)
- v = β₂v + (1-β₂)(∇L)² (second moment / variance)
- θ = θ - η·m̂/√(v̂ + ε) (bias-corrected update)

Default hyperparameters: β₁=0.9, β₂=0.999, ε=1e-8. Adam converges faster than SGD on many problems but may generalize slightly worse.

## AdamW (Adam with Decoupled Weight Decay)
Standard Adam applies weight decay (L2 regularization) to the gradient before moment estimation, which couples regularization with the adaptive learning rate. AdamW decouples weight decay by applying it directly to the parameters: θ = θ - η(m̂/√(v̂ + ε) + λθ).

AdamW is the default optimizer for training large language models and typically outperforms Adam with L2 regularization, especially with learning rate schedules.

## Gradient Clipping
Limits the magnitude of gradients to prevent exploding gradients. Two approaches:
- Clip by value: Clamp each gradient element to [-threshold, threshold]
- Clip by norm: Scale the entire gradient vector if its norm exceeds a threshold

Gradient clipping by norm (typically max_norm=1.0) is standard practice when training transformers and RNNs. It stabilizes training without biasing gradient direction.

## Second-Order Methods
Methods like L-BFGS use curvature information (Hessian or approximations) for more informed updates. While they converge faster per step, each step is much more expensive, making them impractical for large neural networks. Approximate methods like K-FAC provide a middle ground.
