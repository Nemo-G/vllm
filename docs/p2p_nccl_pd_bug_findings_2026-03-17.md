# P2P NCCL PD 联调问题记录（2026-03-17）

## 背景

当前在两台远程机器上进行了跨机 1P1D 的 PD 联调：

- Prefill host A: `ecs-chengfenglin-5979` (`10.12.11.6`)
- Decode host B: `ecs-chengfenglin-64b9` (`10.12.11.5`)
- connector: `P2pNcclConnector`
- 用户入口：`8000` 端口，由 proxy 对外服务
- backend：
  - prefill: `8100`
  - decode: `8200`

联调方式遵循 repo 的 PD serve 模式：

- 用户请求打到 proxy
- proxy 先调用 prefill
- prefill 完成首阶段后，把 KV 交给 decode
- decode 继续生成

---

## 已验证事实

### 1. serve 形态正确

repo 内的标准 PD 示例已经明确：

- `examples/online_serving/disaggregated_prefill.sh`
- `benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py`

其中：

- prefill backend 不对外直接 serve 用户流量
- decode backend 不对外直接 serve 用户流量
- **最终对外入口是 proxy**
- proxy 默认就是 **`8000`**

因此当前部署方式是符合 repo 模式的：

- `8100` → prefill backend
- `8200` → decode backend
- `8000` → PD proxy

### 2. 两个 backend 都已经正常 ready

已确认：

- A 上 `8100 /v1/models` 返回正常
- B 上 `8200 /v1/models` 返回正常
- 两边都完成了：
  - 权重加载
  - torch.compile / warmup
  - CUDA graph capture
  - API server startup

### 3. P2P NCCL 链路本身已建立成功

在 prefill / decode 日志中可以看到多条：

- `ncclCommInitRank Success`

例如：

- `10.12.11.6:14579 -> 10.12.11.5:14580`
- `10.12.11.6:14580 -> 10.12.11.5:14581`
- 等等

这说明：

- 不是“网络不通”
- 不是“NCCL 完全没建立”
- 不是“proxy header 没把对端地址传过去”

也就是说，**链路层是通的**。

---

## 触发错误的现象

在 `8000` 端口上发起真实 completion 请求后：

- proxy 已将请求发往 prefill backend
- prefill backend 返回 `500`
- proxy 自身没有崩，但返回 `{"error": "Internal server error"}`

proxy 日志中的关键证据：

```text
[prefill] start request_id=___prefill_addr_10.12.11.6:14579___decode_addr_10.12.11.5:14580_... url=http://10.12.11.6:8100/v1/completions
RuntimeError: Prefill backend error 500
```

prefill backend 的关键错误：

```text
AttributeError: 'NoneType' object has no attribute 'shape'
```

调用链在：

- `vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_engine.py`
- `send_async -> send_sync`

进一步伴随：

- `TimeoutError: RPC call to sample_tokens timed out`
- `EngineDeadError`

因此：

- 崩溃发生在 **prefill 执行过程中**
- 且是在 **P2P NCCL connector 的发送路径** 上

---

## 根因分析

### 关键文件

- `vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_engine.py`

### 关键代码逻辑

在 `p2p_nccl_connector.py` 中，producer 侧会调用：

```python
kv_cache = extract_kv_from_layer(kv_layer, request.block_ids)
self.p2p_nccl_engine.send_tensor(
    request_id + "#" + layer_name, kv_cache, remote_address
)
```

而 `extract_kv_from_layer(...)` 的逻辑是：

- 如果是 `MLACommonMetadata` 或 `layer.shape[1] == 2`
  - 认为是 `MLA / FlashInfer`
- 如果 `layer.shape[0] == 2`
  - 认为是 `FlashAttention`
- 否则：

```python
return None
```

问题在于：

- 当 layout 不匹配时，这里会返回 `None`
- 但后续代码 **没有判空**
- 仍然把 `None` 传给 `send_tensor(...)`

再进入 `p2p_nccl_engine.py` 的 `send_sync(...)`：

```python
data = {
    "cmd": "PUT",
    "tensor_id": item.tensor_id,
    "shape": tensor.shape,
    "dtype": str(tensor.dtype).replace("torch.", ""),
}
```

于是出现：

```text
AttributeError: 'NoneType' object has no attribute 'shape'
```

---

## 结论

### 当前结论不是 P2P NCCL “完全不可用”

相反，已经可以确认：

- 连接建立成功
- 进程能 ready
- 请求能进入 prefill
- 请求 ID 中携带的 KV 地址能被识别

### 真正的问题是

**当前 `P2pNcclConnector` 对某些 KV layer layout 没有覆盖，但 producer 代码没有对 unsupported layout 做保护，直接把 `None` 送入发送链路，最终在 `send_sync` 崩溃。**

换句话说，这是：

- **一个 connector 兼容性/健壮性问题**
- 而不是单纯的部署问题

---

## 本地已做的最小止血 patch

已经在本地仓库中做了一个最小 patch：

文件：

- `/home/nemo/vllm/vllm/distributed/kv_transfer/kv_connector/v1/p2p/p2p_nccl_connector.py`

修改点：

在 producer 侧发送前增加判空：

```python
kv_cache = extract_kv_from_layer(kv_layer, request.block_ids)
if kv_cache is None:
    logger.warning(
        "Skipping KV transfer for unsupported cache layout: "
        "request_id=%s layer_name=%s kv_layer_shape=%s attn_metadata=%s",
        request_id,
        layer_name,
        tuple(kv_layer.shape),
        type(attn_metadata).__name__,
    )
    continue
self.p2p_nccl_engine.send_tensor(
    request_id + "#" + layer_name, kv_cache, remote_address
)
```

### 这个 patch 的意义

它的作用不是“保证功能正确”，而是：

- 先避免 `NoneType.shape` 这种直接崩溃
- 让系统继续跑下去
- 观察到底哪些层是不支持的
- 判断这是不是一个可以继续 patch 的兼容问题

### 这个 patch 的局限

如果被跳过的层实际上是 decode 必须依赖的 KV 层，那么后续仍可能：

- 结果不正确
- decode 不完整
- 或继续在其他环节失败

因此这个 patch 是：

- **debug patch / mitigation patch**
- 不是最终正确性 patch

---

## 当前最合理的下一步

### 方案

将本地 patch 注入到 remote 容器后重试：

- 不覆盖 remote 原有 `/data/docker-compose.yaml`
- 继续使用新增 YAML 文件
- 通过 bind mount 把 patched `p2p_nccl_connector.py` 挂进容器覆盖对应路径
- 重启 prefill / decode
- 再从 `8000` 端口发起请求

### 目标

观察以下问题：

1. 是否不再因 `NoneType.shape` 崩溃
2. 哪些 layer / shape 被标记为 unsupported layout
3. 请求是否能够继续完成
4. decode 是否能正常生成首个结果

---

## 总结

当前已确认：

- **serve 架构正确**（8000 = proxy）
- **backend ready 正常**
- **P2P NCCL 通路已建立**
- 当前 blocker 是 **`P2pNcclConnector` 在 producer 侧对 unsupported KV layout 返回 `None` 后未做保护**

因此，当前工作重点已从“部署问题”切换为：

- **connector 运行时兼容性调试**
- **验证最小 patch 是否足以让链路继续前进**
