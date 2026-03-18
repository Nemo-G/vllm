# NIXL PD 探索状态记录（2026-03-17）

## 背景

在两台远程机器上进行跨机 PD（Prefill / Decode）联调，目标是：

- 保持 **`8000` 对外 serve**
- prefill / decode 后端拆分到两台机器
- 先尝试 `P2pNcclConnector`，后切换到 `NixlConnector`
- 模型为 `/data/GLM-5-FP8`
- 两台机器都为 8 × B300，位于同一 DC，网络与 NCCL 测试良好

远程机器：

- Host A / Prefill: `ecs-chengfenglin-5979` / `10.12.11.6`
- Host B / Decode: `ecs-chengfenglin-64b9` / `10.12.11.5`

---

## 当前 PD 拓扑

已按照 repo 的 PD serving 模式组织：

- `8000`：proxy
- `8100`：prefill backend
- `8200`：decode backend

这与 repo 中的标准模式一致：

- `examples/online_serving/disaggregated_prefill.sh`
- `benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py`
- `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`

结论：

- **对外 8000 serve 的角色始终应该是 proxy**
- prefill/decode backend 不直接作为用户入口

---

## P2P NCCL 路线总结

### 已验证的事实

1. 两个 backend 都可以正常 ready
2. proxy 可以在 `8000` 跑起来
3. 真实请求可以流入 prefill
4. P2P NCCL link 能建立成功（多条 `ncclCommInitRank Success`）

### 发现的问题

在 GLM-5-FP8 上，`P2pNcclConnector` 对当前模型使用的 KV layout 不兼容：

- 关键 attn metadata: `FlashMLASparseMetadata`
- 典型 KV 层 shape: `(24613, 64, 576)`

`vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py` 中：

- `extract_kv_from_layer(...)` 只覆盖：
  - MLA / FlashInfer
  - FlashAttention
- 对于不支持的 layout，直接 `return None`
- 后续没有判空，直接把 `None` 送入 `send_tensor(...)`
- 最终在 `p2p_nccl_engine.py` 的 `send_sync(...)` 中触发：

```text
AttributeError: 'NoneType' object has no attribute 'shape'
```

### 已做的最小 patch

本地已在：

- `/home/nemo/vllm/vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py`

增加判空保护：

- 如果 `extract_kv_from_layer(...)` 返回 `None`
- 打 warning 并 `continue`
- 不再把 `None` 送入发送链路

### patch 后结果

- 解决了 `NoneType.shape` 的直接崩溃
- 但并没有解决根因
- 真实请求仍然失败，因为大量关键层被跳过 KV transfer
- decode 最终 `sample_tokens` 超时并报 `EngineDeadError`

### 结论

`P2pNcclConnector` 在当前版本下：

- 对这条 `FlashMLASparseMetadata` 路径**不是真正可用**
- 当前问题不是简单部署问题，而是 connector 兼容性问题

相关记录见：

- `docs/p2p_nccl_pd_bug_findings_2026-03-17.md`

---

## 切换到 NIXL 的探索

在确认 P2P NCCL 路线受限后，保留既有 serve 拓扑不变：

- `8000` proxy
- `8100` prefill
- `8200` decode

仅将 connector 切换为 `NixlConnector`。

### 使用的本地新 YAML（未覆盖 remote 原 YAML）

本地生成：

- `/home/nemo/vllm/docs/remote-a-prefill-nixl.yaml`
- `/home/nemo/vllm/docs/remote-b-decode-nixl.yaml`

推送到 remote：

- `/data/docker-compose.prefill-nixl.yaml`
- `/data/docker-compose.decode-nixl.yaml`

并且仍保留 remote 原有：

- `/data/docker-compose.yaml`

未被覆盖。

### NIXL proxy

使用 repo 自带：

- `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`

并将其拷贝到：

- `/data/toy_proxy_server.py`

之后在 Host A 上通过宿主机 Python venv 启动它，对外监听：

- `127.0.0.1:8000`

---

## NIXL 第一阶段问题：UCX 绑错网卡

### 初始失败现象

最开始 NIXL backend 启动即失败，错误为：

```text
nixl_cu13._bindings.nixlBackendError: NIXL_ERR_BACKEND
```

更底层的日志：

```text
UCX ERROR bind(fd=... addr=100.82.0.11:0) failed: Cannot assign requested address
UCX ERROR uct_iface_open(tcp/eth10) failed: Input/output error
Failed to create UCX worker: Input/output error
createBackend: backend creation failed for 'UCX'
```

说明：

- UCX 默认走了 `eth10 / 100.82.*`
- 当前容器环境下这个路径不能正常 bind
- 因此 NIXL backend 初始化失败

### 修复动作

通过容器内最小 probe 验证后，调整为：

- `UCX_NET_DEVICES=bond0`
- `UCX_TLS=tcp,self,sm`
- 并显式设置：
  - Host A: `VLLM_NIXL_SIDE_CHANNEL_HOST=10.12.11.6`
  - Host B: `VLLM_NIXL_SIDE_CHANNEL_HOST=10.12.11.5`
  - side-channel port 分别为 `5560` / `5660`

### 验证结果

使用独立 probe 成功初始化 NIXL agent：

```text
NIXL_OK
```

同时警告：

```text
UCX CUDA support was not found! GPU memory is not supported.
```

这说明：

- 当前镜像里的 UCX/NIXL 路径更像是 **TCP + host memory** 路径
- 不是理想的 GPU-direct UCX 路径

但至少 backend 已经可以启动，而不是初始化即死。

---

## NIXL 第二阶段状态：backend 可启动，真实请求仍失败

### 当前 backend 状态

在切换到 `bond0` + `tcp,self,sm` 后：

- Host A / prefill backend：可以启动并保持 `Up`
- Host B / decode backend：可以启动并保持 `Up`

也就是说：

- 已不再是启动阶段就 `NIXL_ERR_BACKEND`
- backend 初始化问题已被绕过

### 当前 proxy 状态

- Host A 上的 NIXL toy proxy 已成功启动
- 监听在：`127.0.0.1:8000`
- 对外入口保持符合预期的 `8000`

### 当前真实请求现象

对 `8000` 发请求后：

- proxy 返回 HTTP 200
- 但流式转发过程中报错
- `curl` 提示：

```text
transfer closed with outstanding read data remaining
```

proxy 日志显示真正原因是 decode backend 返回了：

```text
httpx.HTTPStatusError: Server error '500 Internal Server Error' for url 'http://10.12.11.5:8200/v1/completions'
```

这说明：

- prefill 阶段大概率已过
- decode 阶段在实际请求处理中崩了

---

## 当前 decode / prefill 侧的新错误特征

### prefill 侧
出现了多次 **UCX segfault**，典型日志：

```text
!!!!!!! Segfault encountered !!!!!!
uct_tcp_ep_am_bcopy
ucp_get_req_handler
ucs_event_set_wait
uct_tcp_iface_progress
ucp_worker_progress
nixlUcxSharedThread::run()
```

### decode 侧
出现了大量 UCX runtime 警告：

- `pending operations were not flushed`
- `object ... was not returned to mpool ucp_requests`
- 大量 `get(multi) into host memory ... tcp/bond0 ...`

并最终伴随 engine 退出/失败。

---

## 当前对 NIXL 的判断

### 已经证明的事实

1. 配置层面已经把 NIXL 起起来了
2. backend 已经能正常进入模型初始化与服务阶段
3. proxy 也可以在 `8000` 上提供对外服务
4. 真实请求已经能进入 proxy 和 backend 链路

### 当前真正的问题

当前 NIXL + UCX 在这个环境下：

- 可以初始化
- 但在真实 decode 传输阶段触发 **UCX/NIXL runtime 不稳定**
- 表现为：
  - prefill 侧 UCX segfault
  - decode 侧 UCX pending operation / request pool 异常
  - proxy 最终感知为 decode backend `500`

### 这说明什么

当前问题已经不是：

- serve 端口问题
- proxy 角色问题
- backend 没 ready
- 网络设备配置完全错误

而是：

- **NIXL/UCX(tcp,bond0) 在当前镜像 / 当前环境 / 当前工作负载下，真实传输阶段仍然不稳定**

---

## 到目前为止的总状态

### 已完成的探索

- 远程机器资源、模型体量、网络条件检查
- P2P NCCL 路线搭建
- P2P NCCL connector 崩溃定位与本地 patch
- 统一 served model name
- NIXL 路线切换
- NIXL backend 初始化失败定位
- NIXL UCX 网卡绑定修正
- NIXL proxy on 8000 启动
- 真实请求打通到 decode 阶段

### 当前稳定结论

1. **PD 的 8000 serve 形态本身没有问题**
2. **P2P NCCL 当前受限于 `FlashMLASparseMetadata` 兼容性**
3. **NIXL 当前受限于 runtime UCX 稳定性 / transport 行为**

---

## 相关文件

### 本地文档

- `docs/pd_deployment_analysis_2026-03-17.md`
- `docs/p2p_nccl_1p1d_deployment_plan_2026-03-17.md`
- `docs/p2p_nccl_pd_bug_findings_2026-03-17.md`
- `docs/nixl_pd_exploration_status_2026-03-17.md`

### 本地 YAML

- `docs/remote-a-prefill-p2pnccl.yaml`
- `docs/remote-b-decode-p2pnccl.yaml`
- `docs/remote-a-prefill-nixl.yaml`
- `docs/remote-b-decode-nixl.yaml`

### remote 上的新文件（未覆盖原始 compose）

- `/data/docker-compose.prefill-p2pnccl.yaml`
- `/data/docker-compose.decode-p2pnccl.yaml`
- `/data/docker-compose.prefill-nixl.yaml`
- `/data/docker-compose.decode-nixl.yaml`
- `/data/toy_proxy_server.py`
- `/data/patches/p2p_nccl_connector.py`

---

## 当前建议的后续方向

如果继续探索，最合理的是：

1. 继续缩小 NIXL 问题：
   - 更小请求
   - 更短输出
   - 非 streaming / streaming 区分
   - 调整 `UCX_TLS`
   - 尝试 `kv_buffer_device=cpu`
   - 若镜像支持，尝试其他 NIXL backend（如 `LIBFABRIC`）

2. 或反过来继续补 `P2pNcclConnector` 对 `FlashMLASparseMetadata` 的真正支持

其中：

- 前者更偏 deployment/runtime 调优
- 后者更接近 connector 开发

目前尚不能说任一 connector 已经在该模型上稳定可用。

---

## 补充分析（backend / Mooncake / 最小 P2P patch）

### Remote 机器与默认 backend 选择判断

补充检查了两台 remote 机器的硬件信息：

- Host A / `ecs-chengfenglin-5979`
- Host B / `ecs-chengfenglin-64b9`

两台机器均为：

- 8 × `NVIDIA B300 SXM6 AC`
- compute capability = `10.3`
- driver = `580.95.05`
- 单卡显存约 `275040 MiB`

这意味着当前环境属于 **Blackwell / SM100** 路径。结合 repo 中：

- `vllm/platforms/cuda.py`
- `vllm/v1/attention/selector.py`

可知当前模型若为 sparse MLA，则会在：

- `FLASHMLA_SPARSE`
- `FLASHINFER_MLA_SPARSE`

之间做自动选择。

### remote 原始单机非 PD compose 与模型 config 判断

检查 remote 原始：

- `/data/docker-compose.yaml`

发现其单机非 PD 启动参数中 **没有显式设置 `--attention-backend`**，即 backend 走自动选择。

同时检查：

- `/data/GLM-5-FP8/config.json`

关键字段如下：

- `index_topk = 2048`
- `qk_nope_head_dim = 192`
- `qk_rope_head_dim = 64`
- `v_head_dim = 256`
- `num_attention_heads = 64`

这说明当前模型确实是 **sparse MLA** 模型。

### 为什么基本不能切到 `FLASHINFER_MLA_SPARSE`

repo 中：

- `vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py`

明确要求：

- `qk_nope_head_dim == 128`
- 且模型配置中存在 `index_topk`

而当前 `/data/GLM-5-FP8/config.json` 中：

- `qk_nope_head_dim = 192`

因此：

- **`FLASHINFER_MLA_SPARSE` 对当前模型按现有代码不兼容**
- 也即，尝试通过仅切 backend 来绕过 `FlashMLASparseMetadata` 路径，当前基本不可行

结合这一点，当前单机非 PD 和 PD 路径中，模型大概率默认落到：

- **`FLASHMLA_SPARSE`**

这与此前在 P2P 排障中观察到的：

- `FlashMLASparseMetadata`

是一致的。

### MooncakeConnector 的现实判断

进一步检查了 remote 当前使用镜像：

- `unity-cn-registry.cn-shanghai.cr.aliyuncs.com/ai/vllm-openai:glm5-cu130-nightly-transformers-git`

在该镜像中：

- `mooncake` Python 包可 import
- `vllm` 可 import
- 但 `mooncake.engine` import 失败

实际错误为：

```text
ImportError: libcudart.so.12: cannot open shared object file: No such file or directory
```

随后在镜像内进一步检查到：

- 镜像实际提供的是 `libcudart.so.13`
- `engine.so` 的动态依赖中明确要求 `libcudart.so.12`

这说明当前问题不是简单的 `LD_LIBRARY_PATH` 没配好，而是：

- **Mooncake 的核心 `engine.so` 二进制绑定在 CUDA 12 runtime**
- **当前 GLM 镜像是 CUDA 13 runtime**
- 因此属于 **CUDA 主版本 ABI / runtime 不匹配**

结论：

- `MooncakeConnector` 在原理上仍值得作为高性能替代路线评估
- 但在当前 `glm5-cu130-nightly` 镜像中，**并非开箱即用**
- 若要继续 Mooncake 路线，现实上需要：
  1. 更换为 Mooncake-compatible 镜像
  2. 或在当前 CUDA 13 镜像中重新安装 / 重编 Mooncake engine

因此，Mooncake 当前不属于“快速补环境即可试”的路线。

### MultiConnector 的现实判断

检查：

- `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`

可知 MultiConnector 的语义是：

- **load**：从第一个能命中的 connector 读取
- **save**：对所有 connector 都写一份

它本质是 connector orchestration / 组合器，而不是新的高性能传输后端。

因此对于当前问题：

- P2P 在 `FLASHMLA_SPARSE` 上不兼容
- NIXL runtime 不稳
- Mooncake 当前镜像依赖不匹配

MultiConnector **不会直接解决任何一个根因**，反而会增加：

- save 路径复杂度
- finished/send 协调复杂度
- 排障噪音

结论：

- **当前不建议把 MultiConnector 作为主探索路线**

### 当前更现实的最小工程方向

在已排除：

- 单纯切 `FLASHINFER_MLA_SPARSE`
- 当前镜像内直接切 Mooncake
- 依赖 MultiConnector 组合规避问题

之后，若继续面向“1P1D 吞吐优先、尽量少改逻辑”的方向，最现实的 repo 内工程路线变为：

1. 继续压 NIXL runtime 稳定性
2. 或对 `P2pNcclConnector` 做 **最小兼容 patch**

所谓最小 patch，当前判断应仅集中在：

- `vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py`

中的：

- `save_kv_layer()` 里的 `extract_kv_from_layer(...)`
- `start_load_kv()` 里的 `inject_kv_into_layer(...)`

目标不是重构 connector，而是：

- **显式识别 `FlashMLASparseMetadata`**
- 将其纳入当前 MLA block-first (`layer[block_ids, ...]`) 路径验证

这属于当前最贴近目标、且不需要换镜像的最小代码尝试方向。

### remote 原始单机非 PD 服务恢复与进一步确认

之后已在 Host A 上恢复原始：

- `/data/docker-compose.yaml`

对应的单机非 PD 服务。恢复过程中发现：

- 占用 `8000` 的并不是 container，而是此前 NIXL 探索遗留的宿主机进程：
  - `/data/nixl-proxy-venv/bin/python /data/toy_proxy_server.py --host 127.0.0.1 --port 8000 ...`
- 将该进程 kill 后，重新执行原始 compose 启动，单机服务恢复成功

继续跟踪 `docker logs` 后，确认：

- 原始单机服务可以正常进入模型加载阶段
- worker / NCCL 初始化正常
- 模型开始加载 `142` 个 safetensors shard

并且日志中明确出现：

```text
Using FLASHMLA_SPARSE attention backend out of potential backends: ['FLASHMLA_SPARSE'].
```

这进一步证明：

1. `/data/GLM-5-FP8` 在当前镜像与当前 B300/SM100 环境下本身是可正常运行的
2. 当前模型在非 PD 路径下的**实际默认 backend 就是 `FLASHMLA_SPARSE`**
3. 因此，PD 路线中观察到的：
   - `FlashMLASparseMetadata`
   - P2P 对该路径不兼容

   都不是偶然分支，而是该模型在当前环境中的标准执行路径

这也意味着：

- PD 分离问题的关键不在于“模型本身是否能在当前 backend 下运行”
- 而在于“connector 是否能承接 `FLASHMLA_SPARSE` 这条标准路径”

对当前路线判断的影响为：

- **P2P**：问题进一步收敛为 connector 对 `FLASHMLA_SPARSE` 路径的兼容性不足
- **NIXL**：问题进一步收敛为 transport / runtime 稳定性，而不是 backend 选择错误
- **Mooncake**：当前仍然主要受限于镜像内 CUDA 12/13 ABI 不匹配
