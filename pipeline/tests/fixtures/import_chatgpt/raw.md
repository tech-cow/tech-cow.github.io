# Self-Attention in one picture

Self-attention lets every token look at every earlier token. A GPU hour might cost $2, but the idea is free.

## The formula

Each head computes \( QK^T \) and then:

\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

<!-- generated note -->
Here $d_k$ is the key size, so a dict like {"q": 1} is just an example and `<think>` is not a tag.

```python
att = q @ k.transpose(-2, -1)  # {not escaped} $x$
```

![attention map](https://files.example.test/file-AbC123/download) ![third party](https://images.example.org/cat.png)

See <https://arxiv.org/abs/1706.03762> for details.

### Shapes

    B, T, C = x.shape
    print(B, T, C)
