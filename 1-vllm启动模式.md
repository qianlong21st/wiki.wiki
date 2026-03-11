# 1.1 grpc_server
服务端绑定了grpc的端口，客户端和服务端通过grpc+proto进行通信
```
python -m vllm.entrypoints.grpc_server \
  --model meta-llama/Llama-3.2-70B-Instruct \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-size-local 1 \
  --data-parallel-start-rank 0 \
  --data-parallel-address 192.168.1.100 \
  --data-parallel-rpc-port 13345 \
  --distributed-executor-backend mp \
  --port 50051 \
  --host 0.0.0.0
```
其中vllm_engine.proto中定义了如下通信协议：
```
service VllmEngine {
  // Submit a generation request (supports streaming)
  rpc Generate(GenerateRequest) returns (stream GenerateResponse);

  // Submit an embedding request
  rpc Embed(EmbedRequest) returns (EmbedResponse);

  // Health check
  rpc HealthCheck(HealthCheckRequest) returns (HealthCheckResponse);

  // Abort a running request
  rpc Abort(AbortRequest) returns (AbortResponse);

  // Get model information
  rpc GetModelInfo(GetModelInfoRequest) returns (GetModelInfoResponse);

  // Get server information
  rpc GetServerInfo(GetServerInfoRequest) returns (GetServerInfoResponse);
}
```
客户端和Server端支持通过stream grpc进行流式传输进行通信。
```python
# 创建grpc channel和stub
channel = grpc.aio.insecure_channel(f"localhost:{port}")
stub = vllm_engine_pb2_grpc.VllmEngineStub(channel)
# 发起rpc请求进行通信
request = vllm_engine_pb2.HealthCheckRequest()
response = await stub.HealthCheck(request, timeout=5.0)
```
# 1.2 CLI Server（HTTP通信）
通过CLI命令直接拉起http服务，对应服务端入口地址：vllm/entrypoints/cli/serve.py
```
vllm serve meta-llama/Llama-3.2-3B-Instruct \
  --port 8000 \
  --max-model-len 8192 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9
```
# 1.3 vllm.entrypoints.openai.api_server
通过openai兼容的接口启动的server是通过FastAPI框架拉起的HTTP服务
```python
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --host 0.0.0.0 \
  --port 8000
```

# 1.4 API调用形式进行离线批量推理
```python
from vllm import LLM, SamplingParams
import time

# 1. 初始化模型
llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct",  # 模型路径（本地或远程）
    tensor_parallel_size=1,            # 张量并行度
    gpu_memory_utilization=0.9,        # GPU内存利用率
    max_model_len=8192,                # 最大模型长度
    dtype="bfloat16",                  # 精度
    download_dir="./models",           # 模型下载目录
    load_format="auto",                # 加载格式
    trust_remote_code=True,           # 信任远程代码
    enforce_eager=True,                # 禁用图优化，便于调试
)

# 2. 配置采样参数
sampling_params = SamplingParams(
    temperature=0.8,                   # 温度
    top_p=0.95,                       # Top-p采样
    top_k=50,                         # Top-k采样
    max_tokens=1024,                  # 最大生成长度
    stop=["<|endoftext|>", "\n\n"],   # 停止词
    skip_special_tokens=True,         # 跳过特殊token
    n=1,                              # 每个输入生成N个结果
    best_of=1,                        # 从N个结果中选择最佳
    presence_penalty=0.1,             # 存在惩罚
    frequency_penalty=0.1,            # 频率惩罚
)

# 3. 准备批量提示词
batch_prompts = [
    "请解释量子计算的基本原理，包括量子比特、叠加和纠缠的概念。",
    "写一个关于人工智能助手的科幻短故事，要求包含时间旅行元素。",
    "用Python实现一个快速排序算法，并解释其时间复杂度。",
    "翻译以下中文为英文：'人工智能正在改变我们与世界互动的方式。'",
    "分析可再生能源（太阳能、风能）在当前能源转型中的优势和挑战。",
    "给一个初中生解释相对论的基本思想，用简单的例子说明。",
    "写一首关于秋天的五言绝句，包含'秋风'、'落叶'、'明月'三个意象。",
    "设计一个简单的推荐系统架构，用于电商网站的商品推荐。",
    "解释区块链技术如何保证交易的安全性和不可篡改性。",
    "写一段代码，从API获取天气数据并解析JSON响应。"
]

# 4. 执行批量推理
print(f"开始批量推理，共 {len(batch_prompts)} 个提示...")
start_time = time.time()

outputs = llm.generate(batch_prompts, sampling_params)

end_time = time.time()
print(f"批量推理完成，耗时: {end_time - start_time:.2f} 秒")
print(f"平均每个提示: {(end_time - start_time)/len(batch_prompts):.2f} 秒")

# 5. 处理输出结果
for i, output in enumerate(outputs):
    print(f"\n{'='*60}")
    print(f"提示 {i+1}:")
    print(f"输入: {batch_prompts[i][:100]}..." if len(batch_prompts[i]) > 100 else f"输入: {batch_prompts[i]}")
    print(f"{'-'*40}")
    print(f"生成结果:")
    print(f"{output.outputs[0].text}")
    print(f"{'-'*40}")
    print(f"统计: {len(output.outputs[0].token_ids)} tokens")
```




