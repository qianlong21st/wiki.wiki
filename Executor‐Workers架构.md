* [整体流程](https://zhuanlan.zhihu.com/p/1900126076279160869)
* [Executor‐Workers架构整体介绍](https://zhuanlan.zhihu.com/p/1900613601577899465)
* [kvcache初始化](https://zhuanlan.zhihu.com/p/1900932850829730567)
* [加载模型权重](https://zhuanlan.zhihu.com/p/1908151478557839879)
* [调度器策略](https://zhuanlan.zhihu.com/p/1908153627639551302)
* [KVCacheManager与PrefixCaching](https://zhuanlan.zhihu.com/p/1916181593229334390)
* [使用AsyncLLM做异步推理](https://zhuanlan.zhihu.com/p/1916187125931554299)
# 1 v0和v1架构的区别
<img width="793" height="663" alt="image" src="https://github.com/user-attachments/assets/22068295-e56b-4ffe-b075-9aab6ee32c9e" />

上图右侧描述的v1架构中Scheduler和Executor都位于EngineCoreProc所在的进程上。如本文第一章offline batching的流程图所示，Scheduler决定单次调度步骤中要送去推理的请求，并将这些请求发送给Executor。
一个Executor下管理着若干workers，每个workers位于独立的进程上，可以理解成一个workers占据着一张卡
Executor负责把请求broadcast到各个workers上
各个workers接收到请求，负责执行实际的推理过程，并将推理结果返回给Executor。

相比于V0，V1这种架构设计的优势在于：在V0中，worker0既要负责调度和数据分发、又要负责实际的推理计算。如此一来，各个workers间存在负载不均的问题，而worker0将成为性能的瓶颈。而V1通过拆分【调度】和【计算】过程解决了这个问题。




