# 1. 模型推理
[模型推理中的并行策略](https://finance.sina.com.cn/tech/digi/2025-11-29/doc-infzamtv8010291.shtml)
## 1.1 TP分组

```python
# 核心分组公式
tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
tp_group_size = tensor_parallel_size
num_tp_groups = world_size // tensor_parallel_size
```
假设有8个worker进程（rank 0-7），TP=4：
```
进程排名(rank): 0  1  2  3  4  5  6  7
TP组0:         [0, 1, 2, 3]  # 包含rank0-3
TP组1:         [4, 5, 6, 7]  # 包含rank4-7
组内驱动worker: 0            4
```
