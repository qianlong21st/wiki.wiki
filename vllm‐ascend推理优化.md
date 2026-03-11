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

