# 1. 模型推理
[模型推理中的并行策略](https://finance.sina.com.cn/tech/digi/2025-11-29/doc-infzamtv8010291.shtml)

DP并行：
通信开销：进行一次All Reduce和梯度更新
<img width="732" height="443" alt="image" src="https://github.com/user-attachments/assets/6e194e13-f393-4a5c-b79e-bb80c43c5e17" />

TP并行：
张量切分方式分为按行进行切分和按列进行切分，分别对应行并行（Row Parallelism）（权重矩阵按行分割）与列并行（Column Parallelism）（权重矩阵按列分割）。
<img width="716" height="395" alt="image" src="https://github.com/user-attachments/assets/02ae1e43-18f5-408e-807b-0eaf18d0508b" />
每个节点处理切分后的子张量。最后，通过集合通信操作（如 All-Gather 或 All-Reduce）来合并结果。
<img width="707" height="501" alt="image" src="https://github.com/user-attachments/assets/81f28640-ad1f-403d-ac29-87d95bf94e61" />

## 1.1 TP并行及driver_worker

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

由前述描述的TP并行可知，driver_wroker主要负责拆分到所有TP上的GPU之间的通信。至于分割了多少个TP则，由其余的DP、PP、TP组合而得到。
其中word_size = DP * PP * TP.


