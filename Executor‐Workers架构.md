* [[整体流程](https://zhuanlan.zhihu.com/p/1900126076279160869)](https://zhuanlan.zhihu.com/p/1900126076279160869)
* [[Executor‐Workers架构整体介绍](https://zhuanlan.zhihu.com/p/1900613601577899465)](https://zhuanlan.zhihu.com/p/1900613601577899465)
* [[kvcache初始化](https://zhuanlan.zhihu.com/p/1900932850829730567)](https://zhuanlan.zhihu.com/p/1900932850829730567)
* [[加载模型权重](https://zhuanlan.zhihu.com/p/1908151478557839879)](https://zhuanlan.zhihu.com/p/1908151478557839879)
* [[调度器策略](https://zhuanlan.zhihu.com/p/1908153627639551302)](https://zhuanlan.zhihu.com/p/1908153627639551302)
* [[KVCacheManager与PrefixCaching](https://zhuanlan.zhihu.com/p/1916181593229334390)](https://zhuanlan.zhihu.com/p/1916181593229334390)
* [[使用AsyncLLM做异步推理](https://zhuanlan.zhihu.com/p/1916187125931554299)](https://zhuanlan.zhihu.com/p/1916187125931554299)

# 1 v0和v1架构的区别

<img width="793" height="663" alt="image" src="https://github.com/user-attachments/assets/22068295-e56b-4ffe-b075-9aab6ee32c9e" />

上图右侧描述的v1架构中Scheduler和Executor都位于EngineCoreProc所在的进程上。如本文第一章offline batching的流程图所示，Scheduler决定单次调度步骤中要送去推理的请求，并将这些请求发送给Executor。
一个Executor下管理着若干workers，每个workers位于独立的进程上，可以理解成一个workers占据着一张卡
Executor负责把请求broadcast到各个workers上
各个workers接收到请求，负责执行实际的推理过程，并将推理结果返回给Executor。

相比于V0，V1这种架构设计的优势在于：在V0中，worker0既要负责调度和数据分发、又要负责实际的推理计算。如此一来，各个workers间存在负载不均的问题，而worker0将成为性能的瓶颈。而V1通过拆分【调度】和【计算】过程解决了这个问题。

# 2 内部架构

现在我们已经通过vllm官方的示例图，初步了解了V1下Executor-Workers的架构，现在我们扩展这张架构图，来看更多的细节，为了画图简明，这里我们只展示了其中1个worker，没有画出全部workers：

<img width="936" height="931" alt="image" src="https://github.com/user-attachments/assets/9af510e5-3447-459b-9327-3db318821b1e" />

上图展示的是使用MultiprocExecutor下的架构，如前文所说，该类型的Executor常被用于单机多卡的推理场景，我们按照从上到下，从左到右的顺序来解读上图。


1、MultiprocExecutor和Scheduler都位于EngineCoreProc所在的进程中。Scheduler负责决定单次调度步骤中，要送去推理的reqs，并将这些reqs传递给MultiprocExecutor。


2、在MultiprocExecutor上，我们将创建一个rpc_broadcast_mq队列

* 该队列存储着Executor要broadcast给各个workers的【小数据(<=10MB)】，而【大数据(>10MB)】则不会进入此队列，而是通过zmq socket进行传输。
* 每条数据可以被粗糙理解成是(method, data)的形式，data = 数据本身，method=你期望worker上调用什么样的方法来处理这条数据。
* 针对这个队列、以及大小数据的传输细节，我们将在本文第三部分详细介绍。


3、在MultiProcExecutor上，通过make_worker_process创建子进程：

* 每个进程占据一张卡，每个进程上运行着一个worker实例
* 在创建每个子进程时，我们会将rpc_broadcast_mq_handler，也就是输入队列的句柄也传递给子进程，这里你可以粗糙将“handler（句柄）”理解成是一个“地址”，有了这个地址，每个子进程才知道要去哪里找到并【连接】这个队列，以此读到队列中的数据。相关细节我们同样在后文给出。


4、每个Worker实例又由以下几部分组成：

* WorkerWrapper，每个Worker实例都有属于自己的WorkerWrapper。你可以将它形象理解成是一个worker的manager，它负责管控一个worker的生命周期（创建->销毁）、所占资源、扩展功能（例如在rlhf场景下的一些功能）等等。
* Worker，真正的Worker实例，它上面维护着两个重要队列：

> * rpc_broadcast_mq：正如3中所说，单个worker通过rpc_broadcast_mq_handler这个句柄，连接上了Executor的rpc_broadcast_mq队列，这样它就能从这个队列中读取(method, data)数据。注意，这里说的是【连接】而不是创建，为了强调这一点，图中单worker上的该队列用虚线表示。
> * worker_response_mq：单个worker【创建】的、用于存放这个worker上推理输出结果的队列。同样也会产出worker_response_mq_handler这个句柄。后续这个句柄将通过zmq socket传送给Executor，让Executor可以连接上这个队列，这样Executor就可以获得每个worker的输出结果。

* ModelRunner，一个worker实例下维护着一个ModelRunner实例，这个实例上维护着模型权重分片（model weights sharding）、这块卡上的kv_caches、attn_backend等一系列的具体模型信息，它将最终负责模型权重的加载(load_model)，并执行实际的推理过程。


5、连接Executor和Worker的ZMQ sockets:

* Executor和Worker分属不同的进程，这里依然采用ZMQ sockets做进程间的通信。
* 这里其实创建了多个不同socket（为了表达简便，我统一画成ZMQ sockets），每个socket会用于不同内容的通信，例如：

> * ready_socket：worker进程向Executor发送ready信号 + worker_broadcast_mq_handler
> * local_socket：正如前文所说，除了使用上述的2个队列做Executor->Worker间的输入输出通信外，我们还会直接使用local_socket做输入输出通信。前者用于单机内快速通信较小的数据（<=10MB），后者用于通信大数据(>10MB)。我们会在后文细说这一点。
>   等等


6、worker_busy_loop()：在worker上启动busy loop，持续监听Executor发送的数据、做推理、并将推理结果持续返回给Executor。这样一来，这个worker就无限运转起来了，除非收到用户信号，显式终止掉这个worker，否则这个busy loop不会停止。


到此为止，我们简单总结一下在Executor->Workers的初始化环节都做了什么事：

* 首先，按照上图所示，创建了Executor->Workers架构，特别注意上述2个输入输出队列的初始化和连接。
* 对于每个Worker，我们通过init_device()，将它绑到指定的卡上，并对它做分布式环境初始化（即制定它的分布式通信group）
* 对于每个worker，我们通过load_model()，当ModelRunner实际去加载这个worker所要的模型分片
* 在每个worker上启动run_busy_loop()，让worker持续不断地运转起来。
  更多的细节，请大家自行阅读源码。

接下来，我们着重来讨论这rpc_broadcast_mq和worker_response_mq这两个输入输出队列。

# 3 Executor与Worker间的数据传输机制

我们先快速回顾一下上文的内容：

* （1）在我们的例子中，Executor的具体类型是MultiprocExecutor，它一般适用于单机多卡推理。
* （2）Executor和Worker分属不同的进程，Executor需要把输入数据broadcast到Worker上，Worker需要把推理的输出结果返回给Executor。
* （3）对于小数据(<=10MB)，vllm使用rpc_broadcast_mq和worker_response_mq来做数据传输，这两个队列的本质是[[ShmRingBuffer](https://zhida.zhihu.com/search?content_id=257161760&content_type=Article&match_order=1&q=ShmRingBuffer&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3NzMyODEwNTksInEiOiJTaG1SaW5nQnVmZmVyIiwiemhpZGFfc291cmNlIjoiZW50aXR5IiwiY29udGVudF9pZCI6MjU3MTYxNzYwLCJjb250ZW50X3R5cGUiOiJBcnRpY2xlIiwibWF0Y2hfb3JkZXIiOjEsInpkX3Rva2VuIjpudWxsfQ.RODqp6gVNM0GztJbnDini_fJBVjGH0vQ6n0zAiDQTJE&zhida_source=entity)](https://zhida.zhihu.com/search?content_id=257161760&content_type=Article&match_order=1&q=ShmRingBuffer&zd_token=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJ6aGlkYV9zZXJ2ZXIiLCJleHAiOjE3NzMyODEwNTksInEiOiJTaG1SaW5nQnVmZmVyIiwiemhpZGFfc291cmNlIjoiZW50aXR5IiwiY29udGVudF9pZCI6MjU3MTYxNzYwLCJjb250ZW50X3R5cGUiOiJBcnRpY2xlIiwibWF0Y2hfb3JkZXIiOjEsInpkX3Rva2VuIjpudWxsfQ.RODqp6gVNM0GztJbnDini_fJBVjGH0vQ6n0zAiDQTJE&zhida_source=entity)(环形共享缓存)，其中Shm即我们熟知的shared_memory，而ring是使用环形的方式往shm中读写数据（看不懂也没关系，我们马上来说细节）。
* （4）对于大数据(>24MB)，vllm使用zmq socket来做数据传输。


**为什么要设计2种不同的进程间通信机制，来分别处理【小数据】和【大数据】呢？[这里](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/blob/refs/tags/v0.8.2/vllm/distributed/device_communicators/shm_broadcast.py%23L44)简单说几个我能想到的原因：**

* （1）首先，通过shm的方式读写数据时，不同的进程都从同一块共享内存(shm)上直接读取，这样数据不需要从一个进程的地址空间复制到另一个进程的的地址空间，也就是可以实现数据的“零拷贝访问”
* （2）其次，通过shm的方式读写数据时，可以避免网络协议栈和复制数据的开销，可以实现更高效、更快的数据访问。
* （3）那么，既然shm这么好，为什么只让【小数据】使用它，而让【大数据】走zmq socket呢？这是因为shm是一块固定的内存大小，一旦预分配好，就不能被改变了。在实际使用场景中，可能需要传输的数据量本身就不大，只是会偶发出现一些【大数据】传输的情况，因此我们没必要预留更大的shm空间，来应对这些只是偶发情况，这样会造成内存的浪费。所以我们额外使用zmq socket来处理这些偶发情况。



## 3.1 ShmRingBuffer（共享环形缓存）

我们先来看小数据传输的实现机制，相关代码参见[这里](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/blob/refs/tags/v0.8.2/vllm/distributed/device_communicators/shm_broadcast.py%23L44)


假设我们现在只使用tp，即一个Executor下有若干tp workers，那么：

* Scheduler生成单次调度的结果，将这些结果传递给Executor，我们称单次调度的结果为一个chunk
* Executor拿到单次调度的结果，写入rpc_broadcast_mq（本质是ShmRingBuffer）中
* 这些tp workers都需要从rpc_broadcast_mq读取这个chunk（每个tp worker的输入是相同的）
* 各个tp workers执行推理，并将推理结果写入各自维护的worker_broadcast_mq（本质是ShmRingBuffer）中。
* Scheduler继续生成单次调度结果(chunk)，重复以上步骤。
* 不难发现，对于一个chunk，我们总有1个writer，和1个或若干个readers，例如：

> * rpc_broadcast_mq的chunk中，writer = Executor，readers = tp workers
> * worker_broadcast_mq的chunk中，writer = 某个tp worker，reader = Executor



现在，让我们将ShmRingBuffer想象成是一个存储站：

这个存储站中有max_chunks个柜子，每个柜子用于存储一块数据（chunk），max_chunk默认值为10
每个柜子的最大数据存储量为max_chunk_bytes，该值当前默认为10MB
每个柜子上有一个面板(metadata)，这个面板上有1 + n_reader个指示灯。其中1这个指示灯代表written_flag，即用于指示writer是否把chunk塞进了柜子（写入完毕），n_reader个指示灯代表reader_flags，分别表示这些readers是否已经将这个chunk读取完毕。
由此可知，对于一个柜子，只有当writer写入完毕后，readers才可以去读。只有当所有readers都读取完毕后，这个柜子里的chunk才可以被“废弃”，也就是这个柜子才可以重新回到“可写入”的状态，让writer写入新数据。
Scheduler在做一轮又一轮的调度，产出一个又一个的chunk，那么这些chunk就按照顺序，依次装入这些柜子中，当这10个柜子的数据都被轮番用过以后，下一次再来新chunk前，就从0号柜开始复用起（当然要按照上条所说的，检查该柜子是否达到可复用状态），这种环形使用的方式，称之为“ring”。


有了以上这个形象的理解，现在我们再回过头来看vllm代码中的这部分注释，就不难读懂了，而关于代码的更多细节，请大家自行阅读源码：

```python
class ShmRingBuffer:
    def __init__(
        self,
        n_reader: int,
        max_chunk_bytes: int,
        max_chunks: int,
        name: str | None = None,
    ):
        """
        A shared memory ring buffer implementation for broadcast communication.
        Essentially, it is a queue where only one will `enqueue` and multiple
        will `dequeue`. The max size of each item, together with the max number
        of items that can be stored in the buffer are known in advance.
        In this case, we don't need to synchronize the access to
         the buffer.

        Buffer memory layout:
                  data                                 metadata
                    |                                      |
                    | (current_idx)                        | (current_idx)
                    v                                      v
        +-------------------------------+----------------------------------------+
        | chunk0 | chunk1 | ... | chunk | metadata0 | metadata1 | ... | metadata |
        +-------------------------------+----------------------------------------+
        | max_chunks x max_chunk_bytes  | max_chunks x (1 + n_reader) bytes      |

        metadata memory layout: each byte is a flag, the first byte is the written
        flag, and the rest are reader flags. The flags are set to 0 by default.
        +--------------+--------------+--------------+-----+--------------+
        | written_flag | reader0_flag | reader1_flag | ... | readerN_flag |
        +--------------+--------------+--------------+-----+--------------+

        The state of metadata is as follows:

        (case 1) 0???...???: the block is not written yet, cannot read, can write
        (case 2) 1000...000: the block is just written, can read, cannot write
        (case 3) 1???...???: the block is written and read by some readers, can read if not read, cannot write
        (case 4) 1111...111: the block is written and read by all readers, cannot read, can write

        State transition for readers:

        When a reader finds a block that it can read (case 2 or 3), it can yield the block for caller to read.
        Only after the caller finishes reading the block, the reader can mark the block as read.
        Readers only mark the block as read (from 0 to 1), the writer marks the block as ready to read (from 1 to 0).

        State transition for writer:

        When the writer writes to a block (case 1 or 4), it first resets the written flag to 0, converting either case
        to case 1. Then it can yield the block for caller to write. After the caller finishes writing the block, the writer
        can reset the reader flags to 0, and mark the block as written (from 0 to 1).
        NOTE: the order is important here, first reset the reader flags (so that we are still in case 1), then mark the block as written. The state transition is atomic. If we do it in the reverse order, it will go through case 3 and then back to case 2, and readers might read the intermediate case 3, which is not correct.

        During creation, `name` is None and the buffer is created. We can pass the
        created object to other processes by pickling it. The other processes will
        get the name of the shared memory and open it, so that they can access the
        same shared memory buffer.
        """
```

## 3.2 zmq socket

正如前文所说，在Executor和Worker间做大数据(>24MB)的传输时，可以使用zmq socket，这块就是传统的zmq socket构建流程了，没有太多可说的。这里我们想结合worker.worker_busy_loop()（也就是一个worker持续读取输入、进行推理、写入输出）的过程，来具体看一下shm和zmq socket是如何配合运作的。

## 3.3 MessageQueue.enqueue

要入队的MessageQueue下面关联着本地的readers和远端的readers，要入队的数据会广播到本地的readers和远端的readers

* 本地readers中的数据，如果小于24MB则使用共享内存；本地readers中的数据如果大于24MB则使用本地的socket进行通信传输
* 远端readers中的数据，直接使用rpc进行发送。

> * worker中的远端reader使用的是zmq的sub模式
>
> * MultiprocExecutor中的rpc_broadcast_mq采用的pub模式
>
> * MessageQueue构造函数中remote_reader创建逻辑如下，使用了pub模式
>
>   ```
>      if n_remote_reader > 0:
>          # for remote readers, we will:
>          # create a publish-subscribe socket to communicate large data
>          if not connect_ip:
>              connect_ip = get_ip()
>          self.remote_socket = context.socket(XPUB)
>          self.remote_socket.setsockopt(XPUB_VERBOSE, True)
>          remote_subscribe_port = get_open_port()
>   ```

```python
def enqueue(self, obj, timeout: float | None = None):
        """Write to message queue with optional timeout (in seconds)"""
        assert self._is_writer, "Only writers can enqueue"
        all_buffers: list[SizedBuffer] = [b""]
        total_bytes = 6  # 2 bytes for oob buffer count, 4 for main buffer size

        def oob_callback(buf: PickleBuffer) -> bool:
            raw_buf = buf.raw()
            if len(raw_buf) < 1024 * 1024:
                # In-line buffers smaller than 1MiB.
                return True
            all_buffers.append(raw_buf)
            nonlocal total_bytes
            total_bytes += len(raw_buf) + 4
            return False

        all_buffers[0] = pickle.dumps(
            obj, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=oob_callback
        )
        if self.n_local_reader > 0:
            if total_bytes + len(all_buffers[0]) >= self.buffer.max_chunk_bytes:
                with self.acquire_write(timeout) as buf:
                    buf[0] = 1  # overflow
                self.local_socket.send_multipart(all_buffers, copy=False)
            else:
                # Byte 0: 0
                # Bytes 1-2: Count of buffers
                # Then each buffer follows, preceded by 4 bytes containing its length:
                # [4 byte int L][L bytes of buffer content] ...
                with self.acquire_write(timeout) as buf:
                    buf[0] = 0  # not overflow
                    offset = 3
                    buf[1:offset] = to_bytes_big(len(all_buffers), 2)  # oob buf count
                    for buffer in all_buffers:
                        buf_len = len(buffer)
                        # prepend each buffer with 4 bytes containing its size.
                        buf_offset = offset + 4
                        buf[offset:buf_offset] = to_bytes_big(buf_len, 4)
                        buf[buf_offset : (offset := buf_offset + buf_len)] = buffer

        if self.n_remote_reader > 0:
            self.remote_socket.send_multipart(all_buffers, copy=False)
```

## 3.4 worker工作主循环

worker_busy_loop()入口在[[这里](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/blob/refs/tags/v0.8.2/vllm/v1/executor/multiproc_executor.py%23L362)](https://link.zhihu.com/?target=https%3A//github.com/vllm-project/vllm/blob/refs/tags/v0.8.2/vllm/v1/executor/multiproc_executor.py%23L362)

```python
    def worker_busy_loop(self, cancel: threading.Event | None = None):
        """Main busy loop for Multiprocessing Workers"""
        assert self.rpc_broadcast_mq is not None
        while True:
            method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue(
                cancel=cancel, indefinite=True
            )
            try:
                if isinstance(method, str):
                    func = getattr(self.worker, method)
                elif isinstance(method, bytes):
                    func = partial(cloudpickle.loads(method), self.worker)

                output = func(*args, **kwargs)  # 所有worker都执行计算
            except Exception as e:
                # Notes have been introduced in python 3.11
                if hasattr(e, "add_note"):
                    e.add_note(traceback.format_exc())
                logger.exception("WorkerProc hit an exception.")
                # exception might not be serializable, so we convert it to
                # string, only for logging purpose.
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(e)
                continue
			
            if output_rank is None or self.rank == output_rank:  # 只有指定worker返回结果
                self.handle_output(output)
```

上述代码中所有的worker都会执行计算`output = func(*args, **kwargs) `，而只有指定的output_rank worker才会将计算的结果返回回去。对于未返回结果的worker其计算也是有意义的，因为计算过程中会更新重要状态：

- **KV缓存更新**: 每个worker都需要更新自己的KV缓存部分
- **内部状态**: 模型内部状态、激活值等需要更新
- **通信准备**: 为下一轮通信准备数据

比如在TP并行的场景中，所有worker都必须参与集体计算（如矩阵乘法），即使只有rank 0返回最终结果。每个worker计算其负责的张量分片。



## 3.5 async_threading

<img width="904" height="811" alt="image" src="https://github.com/user-attachments/assets/d0526e2c-245f-4cca-9664-731c7d189e7c" />
vLLM中的async scheduling和async_output_busy_loop机制用于优化worker输出处理，避免GPU利用间隙。

当启用async scheduling时，worker进程使用独立的线程处理输出，实现模型执行与输出处理的并行化。

调用流程

1. 异步调度初始化
   在WorkerProc初始化时，如果启用了async scheduling，会创建异步输出队列和后台线程 multiproc_executor.py:574-582 ：

```python
if self.use_async_scheduling:  
    self.async_output_queue: queue.Queue = queue.Queue()  
    self.async_output_copy_thread = Thread(  
        target=self.async_output_busy_loop,  
        daemon=True,  
        name="WorkerAsyncOutputCopy",  
    )  
    self.async_output_copy_thread.start()
```

2. 输出处理路由
   handle_output方法根据use_async_scheduling标志决定输出处理方式 multiproc_executor.py:846-854 ：

* 异步模式: 将输出放入async_output_queue队列，由后台线程处理
* 同步模式: 直接调用enqueue_output将输出放入响应消息队列

3. 异步输出忙循环
   async_output_busy_loop是后台线程的入口点，持续从队列获取输出并处理 multiproc_executor.py:856-860 ：

```
def async_output_busy_loop(self):  
    """Entrypoint for the thread which handles outputs asynchronously."""  
    while True:  
        output = self.async_output_queue.get()  
        self.enqueue_output(output)
```

设计优势：

* 并行处理: 模型执行与输出处理并行进行，减少GPU空闲时间
* 解耦: 输出处理不会阻塞模型推理循环
* 灵活性: 可根据硬件和模型特性动态启用/禁用
# 4. ExecutorWithExternalLauncher启动器介绍

ExecutorWithExternalLauncher模式下会拉起多个相同的vllm实例来进行推理，确保调度、输入数据相同时，一定能得到一个固定的输出。进行了冗余备份。 

| 特性         | **vLLM 常规张量并行 (内部多进程)**                           | **ExecutorWithExternalLauncher (外部启动)**                  |
| ------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **进程关系** | **协同**：多个进程像团队的各个部门，共同处理**一个**请求，各自负责模型的一部分层或张量。 | **冗余**：多个进程像平行的流水线，每个都**独立**处理**全部**请求，运行完整的模型。 |
| **通信需求** | **高频率、低延迟**：需要在生成每个 token 的过程中频繁同步激活值、梯度（训练时）等中间状态。 | **低频率、仅初始化**：主要在启动时同步内存等信息，推理过程**无需同步**。 |
| **输出**     | 整个系统最终只产生**一份**输出。                             | 每个进程都产生一份输出，理论上**多份相同**的输出。           |
| **目标**     | **加速单个请求的处理**（模型并行），提高吞吐量。             | **提高任务级别的可靠性**，或**适配特定部署环境**。           |

如下例子中说明了该模式下是如何启动的：

```python
# torchrun_example.py
from vllm import LLM, SamplingParams

# 创建提示词（所有 rank 相同）
prompts = [
    "Hello, my name is",
    "The president of the United States is", 
    "The capital of France is",
    "The future of AI is",
]

# 创建采样参数（所有 rank 相同）
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# 关键配置：使用 external_launcher 后端
llm = LLM(
    model="facebook/opt-125m",
    tensor_parallel_size=2,  # 必须与 torchrun 的 --nproc-per-node 参数一致
    distributed_executor_backend="external_launcher",  # 指定使用外部启动器
)

# 执行推理
outputs = llm.generate(prompts, sampling_params)

# 所有 rank 将产生相同的输出
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

启动命令如下：

```shell
torchrun --nproc-per-node=2 torchrun_example.py
```

注意nproc-per-node的数目必须等于tensor_parallel_size的数目