# grpc_server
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



