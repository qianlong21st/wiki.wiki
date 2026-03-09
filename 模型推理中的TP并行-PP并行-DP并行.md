# 1. 模型推理
[模型推理中的并行策略](https://finance.sina.com.cn/tech/digi/2025-11-29/doc-infzamtv8010291.shtml)
## 1.1 TP并行及driver_worker
<img width="732" height="443" alt="image" src="https://github.com/user-attachments/assets/6e194e13-f393-4a5c-b79e-bb80c43c5e17" />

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
## 1.2 driver_worker
在vLLM的多进程架构中，driver_worker是张量并行（Tensor Parallel, TP）​ 组中的主协调工作进程，它负责协调组内的多个worker并收集/汇总最终结果。
其计算公式为：`is_driver_worker = rank % tensor_parallel_size == 0`
| 职责                 | 描述                           | 重要性     |
| ---------------------- | -------------------------------- | ------------ |
| **通信协调**​ | 管理TP组内的进程间通信         | 关键       |
| **结果收集**​ | 收集TP组内所有worker的计算结果 | 核心       |
| **梯度同步**​ | 训练时协调梯度同步（如使用TP） | 训练时关键 |
| **资源管理**​ | 管理组内共享资源（如内存）     | 重要       |
| **故障处理**​ | 监控组内worker健康状态         | 容错必需   |



