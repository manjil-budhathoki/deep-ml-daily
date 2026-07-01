# Implementation of SwiGLU Activation Function

We are asked to implement the **SwiGLU** activation function, which is a combination of the **Swish** (or SiLU) activation and the **Gated Linear Unit (GLU)**. SwiGLU is commonly used in modern transformer architectures (such as LLaMA) to improve model performance by introducing a gated mechanism.

The input is a single array `x` of shape `(batch_size, 2d)`. The activation function splits the input into two halves, applies a gating mechanism using the Swish activation, and returns the result of shape `(batch_size, d)`.

The role of each piece is:

- **x1**: the first half of the split tensor, acting as the value to be modulated
- **x2**: the second half of the split tensor, acting as the gate
- **Sigmoid**: applied to `x2` to produce a smooth gating signal between 0 and 1
- **Swish**: `x2 * sigmoid(x2)`, a self-gated, non-monotonic activation
- **Final output**: element-wise multiplication of `x1` and the Swish output

So this function answers questions related to the computation of SwiGLU:

- How to split the input tensor into two equal halves
- How to compute the sigmoid of the gate half
- How to apply the Swish activation to the gate half
- How to combine the value half with the Swish output
- How to round the final result to 4 decimal places

## The Approach

The answer comes down to a straightforward step-by-step breakdown:

### 1. Split the input into two halves

The input `x` has shape `(batch_size, 2d)` along the last axis. We split it into two parts, `x1` and `x2`, each of shape `(batch_size, d)`:

```
x1, x2 = np.split(x, 2, axis=-1)
```

### 2. Compute the sigmoid of the gate half

We apply the sigmoid function element-wise to `x2`:

```
sigmoid(x2) = 1 / (1 + exp(-x2))
```

This squashes the values of `x2` into the range (0, 1), giving us a smooth gating signal.

### 3. Compute the Swish activation

We multiply `x2` by its sigmoid to obtain the Swish output:

```
swish = x2 * sigmoid(x2)
```

Swish is a self-gated, smooth, non-monotonic activation that helps gradients flow better during training.

### 4. Element-wise multiplication with x1

We multiply the first half `x1` with the Swish output to produce the gated result:

```
output = x1 * swish
```

This is where the gating mechanism takes effect—`x1` is modulated by the Swish output of `x2`.

### 5. Round the result

Finally, we round the output to 4 decimal places to ensure numerical stability and match the expected output format:

```
np.round(output, 4)
```

## Result

After performing the split, sigmoid, Swish, multiplication, and rounding steps, we obtain the SwiGLU activation output of shape `(batch_size, d)`.

*That's the Implementation of SwiGLU Activation Function.*
