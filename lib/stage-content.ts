// Site copy for each stage: topics and acceptance criteria (adapted from the learning plan).
// Stable ids, titles and hours come from curriculum/lessons.yaml.
// `short` is the label used in breadcrumbs and the sidebar.
export const stageContent: Record<string, { short: string; topics: string; acceptance: string }> = {
  'linear-algebra': {
    short: 'Linear Algebra',
    topics: '向量、矩阵、维度、点积、线性变换、Tensor Shape 和 PyTorch 张量计算。每个核心数学概念立即连接 GPT-2 的实际代码。',
    acceptance: '手算点积和矩阵乘法，推导 [B, T, C] 张量经过线性层的 shape，解释 GPT-2 权重矩阵的计算用途。',
  },
  transformer: {
    short: 'Transformer',
    topics: '理解模型究竟是什么：从 checkpoint、tokenizer、embedding 一直走到 Transformer 和 logits。',
    acceptance: '独立画出 GPT-2 完整的 forward pass，并解释关键张量的 shape。',
  },
  'inference-execution': {
    short: 'Inference Execution',
    topics: '自回归生成、Sampling、Prefill、Decode、KV Cache、GQA、显存估算。',
    acceptance: '自己实现一个带 KV Cache 的最小生成循环，并对比缓存前后的行为。',
  },
  'gpu-fundamentals': {
    short: 'GPU Fundamentals',
    topics: 'GPU 内存层次、SM、CUDA Kernel、GEMM、GEMV、FLOPS、Arithmetic Intensity、Roofline。',
    acceptance: '根据模型参数量、精度和 GPU 带宽，估算 Decode 的理论性能上限。',
  },
  'inference-engine': {
    short: 'Inference Engine',
    topics: 'Continuous Batching、PagedAttention、RadixAttention、FlashAttention、Chunked Prefill、CUDA Graph、Quantization、Speculative Decoding。',
    acceptance: '通过小规模 benchmark，验证三种优化机制分别解决了什么瓶颈。',
  },
  'distributed-inference': {
    short: 'Distributed Inference',
    topics: 'TP、PP、EP、MoE、AllReduce、All-to-All、NVLink、RDMA、PD 分离 (Prefill/Decode Disaggregation)。',
    acceptance: '解释一个大型 MoE 模型在多机多卡运行时，计算、显存和通信之间的关系。',
  },
  'comprehensive-validation': {
    short: 'Comprehensive Validation',
    topics: '结合 SGLang、实际 GPU benchmark 和推理服务平台设计，把阶段零到阶段五串联起来。',
    acceptance: '独立完成一次从模型结构到生产推理性能的分析。',
  },
};
