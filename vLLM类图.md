```plantuml
@startuml
'https://plantuml.com/class-diagram

abstract class EngineCoreClient
{
+ def add_request(self, request: EngineCoreRequest) -> None
+ def abort_requests(self, request_ids: list[str]) -> None
+ def execute_dummy_batch(self) -> None
+ async def execute_dummy_batch_async(self) -> None



}
class InprocClient
{
}
class MPClient
{
+ def start_engine_core_monitor
- resources : BackgroundResources
- pending_messages: deque[tuple[zmq.MessageTracker, Any]]
- input_socket: make_zmq_socket(input_address, zmq.ROUTER, bind=True)
- output_socket：make_zmq_socket(output_address, zmq.PULL)
- core_engines： list[EngineIdentity]
}
note left of MPClient
input_socket: Router/Declare模式，每个Engine有唯一的标志符，指定标志符时为精准发送，否则为广播。
进行了bind，等待Engine的连接，可向Engine发送推理请求
output_socket：PULL模式，接收Engine的推理结果
stats_sub_socket： SUB模式，订阅Coordinator的负载统计信息
start_engine_core_monitor中会监控所有的Engine process，当存在进程挂掉时退出
end note

class AsyncMPClient
{
- outputs_queue: Queue[EngineCoreOutputs/Exception]
+ def process_outputs_socket
}

class SyncMPClient
{
}

class DPAsyncMPClient
{
}
class DPLBAsyncMPClient
{
}

EngineCoreClient <|-- InprocClient
EngineCoreClient <|-- MPClient
MPClient <|-- AsyncMPClient
MPClient <|-- SyncMPClient
AsyncMPClient <|-- DPAsyncMPClient
DPAsyncMPClient <|-- DPLBAsyncMPClient

class LLM
{
- llm_engine : LLMEngine
+ generate(prompts, sampling_params, use_tqdm, lora_request, priority)
+ apply_model
+ beam_search
+ preprocess_chat
+ chat
+ encode
+ embed
+ classify
+ reward
+ score
+ reset_prefix_cache
}


class LLMEngine
{
- processor: Processor(vllm_config, tokenizer)
- output_processor : OutputProcessor(tokenizer)
- engine_core: EngineCoreClient(multiprocess_mode, asyncio_mode, vllm_config, executor_class)
+ get_supported_tasks
+ abort_request
+ add_request
+ def step(self) -> Union[list[RequestOutput], list[PoolingRequestOutput]]
+ reset_mm_cache
+ get_tokenizer
+ def has_unfinished_requests
}

note left of LLMEngine
2.1 output_processor.has_unfinished_requests
2.2 step
end note

'note left of LLMEngine:has_unfinished_requests
'end

class EngineCoreRequest
{

}

class Processor
{
+ process_inputs(...) -> tuple[Optional[str], EngineCoreRequest]
- input_preprocessor: InputPreprocessor
}

class InputPreprocessor
{
+ preprocess(prompt, tokenization_kwargs)
}

Processor *-- InputPreprocessor : "1.3 preprocess"

class OutputProcessor
{

+ def add_request(request: EngineCoreRequest,  prompt: Optional[str], ...)
+ def abort_requests(request_ids) -> list[str]

}

Processor --> EngineCoreRequest
LLMEngine *-- EngineCoreClient : "1.5 engine_core.add_request"
LLMEngine *-- OutputProcessor : "1.4 output_processor.add_request"
LLM *-- LLMEngine : "1.llm.generate(xxx)\n2._run_engine\n3.sort output requests by request id "
LLMEngine *-- Processor: "1.1. processor.process_inputs"
LLM --> RequestOutput : "3.1 产生output"


class DPCoordinator
{
proc: multiprocessing.Process
}

class DPCoordinatorProc
{
- ctx : zmq.Context
- engines : EngineState
+ def run_coordinator
+ def process_input_socket
}

class EngineState
{
+ request_counts : [0, 0] # [waiting, running]
}
DPCoordinatorProc *-- EngineState
DPCoordinator *-- DPCoordinatorProc


class CoreEngineProcManager
{
}

class CoreEngineActorManager
{
}

class EngineCore
{
- scheduler: SchedulerInterface
- model_executor: Executor
+ def add_request
+ def abort_requests
+ def step
+ def post_step
+ def step_with_batch_queue
+ def shutdown
+ def profile
+ def reset_mm_cache
+ def reset_prefix_cache
+ def save_sharded_state
+ def collective_rpc
}

class EngineCoreProc
{
+ def startup_handshake
+ def run_engine_core
+ def run_busy_loop
- def _init_data_parallel
- def _process_input_queue
- def _process_engine_step
- def _handle_client_request
+ def process_input_sockets
+ def process_output_sockets
}

class DPEngineCoreProc
{
+ def _init_data_parallel
+ def shutdown
+ def add_request
+ def _handle_client_request
+ def run_busy_loop
+ def reinitialize_distributed
}

class DPEngineCoreActor
{
+ def run
}

EngineCore <|-- EngineCoreProc
EngineCoreProc <|-- DPEngineCoreProc
DPEngineCoreProc <|-- DPEngineCoreActor


class SchedulerInterface
{
+ def add_request
+ def finish_requests
+ def get_num_unfinished_requests
+ def has_unfinished_requests
+ def has_finished_requests
+ def has_requests
+ def reset_prefix_cache
+ def shutdown
}
class Scheduler
{
}
SchedulerInterface <|-- Scheduler
EngineCore *-- SchedulerInterface
EngineCore *-- Executor
CoreEngineProcManager *-- EngineCore
CoreEngineActorManager *-- EngineCore


class BackgroundResources
{
- engine_manager: CoreEngineProcManager/CoreEngineActorManager
- coordinator: DPCoordinator
-
}

BackgroundResources *-- CoreEngineProcManager
BackgroundResources *-- CoreEngineActorManager
BackgroundResources *-- DPCoordinator

MPClient *-- BackgroundResources
@enduml
```