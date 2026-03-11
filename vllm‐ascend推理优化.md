# 具体优化
1. CPU Binding
[CPU Binding](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/cpu_binding.html)
```
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct",
    additional_config={"enable_cpu_binding": True},
)
```
2. XliteGraph
```
pip install xlite

import os
from vllm import LLM

# xlite supports the decode-only mode by default, and the full mode can be enabled by setting: "full_mode": True
model = LLM(model="path/to/Qwen3-32B", tensor_parallel_size=8, additional_config={"xlite_graph_config": {"enabled": True, "full_mode": True}})
outputs = model.generate("Hello, how are you?")
```
additional_config中指定xlite_graph_config相关配置，对应论文及详细说明见：https://atomgit.com/openeuler/GVirt/blob/master/xlite/README.md

3. 推测解码
使用草稿模型进行推测解码，正式模型
```
#!/bin/bash
# production_inference.sh

# 环境配置
export VLLM_PLUGINS=ascend_vllm
export VLLM_USE_MODELSCOPE=true
export VLLM_ASCEND_ENABLE_MATMUL_ALLREDUCE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# 启动推理服务
vllm serve Qwen/Qwen3-VL-4B-Instruct \
  --speculative-model Qwen/Qwen2-VL-2B-Instruct \
  --num-speculative-tokens 4 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.85 \
  --speculative-disable-by-batch-size 24 \
  --spec-decoding-acceptance-method rejection_sampler \
  --enforce-eager \
  --disable-precision-check \
  --quantization none \
  --trust-remote-code \
  --port 8000 \
  --host 0.0.0.0
```
显存和kv cache占用会翻倍。


3. RL训练中可开启睡眠模式
vLLM-Ascend 的睡眠模式（Sleep Mode）主要用于解决在 强化学习（RL）后训练​ 等复杂工作负载中的内存管理问题。其核心需求和使用场景如下：
为什么需要睡眠模式？
内存高效利用：在 RL 训练过程中，策略模型通常会先使用 vLLM 等推理引擎进行自回归生成，随后进行前向/后向传播优化。生成阶段和训练阶段可能采用不同的模型并行策略，若不及时释放生成过程中占用的 KV 缓存，会导致 NPU 内存持续被占用，影响训练效率。
避免资源争用：通过卸载模型权重、清除 KV 缓存，睡眠模式可以确保 NPU 内存资源在生成与训练任务之间得到合理调度，防止内存不足或竞争导致的性能下降。
主要使用场景
强化学习后训练：尤其是在 PPO、GRPO、DPO 等在线算法中，需要频繁在生成（推理）与训练之间切换，睡眠模式能够动态释放不再需要的内存。
多模型切换：当需要从当前模型切换到另一个模型，或更新当前模型时，可通过睡眠模式彻底清空内存中的权重与缓存。
长时服务与资源回收：在在线服务场景中，若一段时间内没有请求，可通过睡眠模式暂时释放 NPU 内存，待有新请求时再快速唤醒，提升整体资源利用率。
两个睡眠级别
一级睡眠：卸载模型权重到 CPU 内存，并清除 KV 缓存。适用于后续还会继续使用同一个模型的场景。
二级睡眠：同时丢弃模型权重和 KV 缓存（内容被遗忘）。适用于需要切换不同模型或更新模型权重的场景。
总结
睡眠模式是 vLLM-Ascend 为适应 RL 等复杂训练流程而设计的关键内存管理机制，通过按需释放 NPU 内存，实现生成与训练阶段的高效衔接，避免内存浪费与争用，尤其适合需要频繁切换模型或长时间运行的服务场景。




