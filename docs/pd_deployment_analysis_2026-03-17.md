# PD 分离部署分析（2026-03-17）

## 背景

目标是在两台远程机器之间评估并设计 vLLM 的 PD（Prefill / Decode）分离部署方案。

远程机器：

- Remote A: `ssh -A -p 8091 root@101.89.57.74`
  - hostname: `ecs-chengfenglin-5979`
- Remote B: `ssh -A -p 8090 root@101.89.57.74`
  - hostname: `ecs-chengfenglin-64b9`

用户补充约束：

- 追求目标是**极致吞吐**，不是优先 tail latency / 最低改造复杂度。
- 两台设备位于**同一个 DC**。
- 已验证**网络带宽良好**。
- 已验证**NCCL tests 通过且表现良好**。

因此，本分析需要从“稳妥优先”切换为“吞吐优先”。

---

## 代码库与 vLLM PD 能力总结

当前仓库中与 PD 分离相关的核心内容：

- `docs/features/disagg_prefill.md`
- `examples/online_serving/disaggregated_prefill.sh`
- `examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/disagg_example_p2p_nccl_xpyd.sh`
- `tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh`
- `vllm/config/kv_transfer.py`

关键点：

- vLLM 的 PD 分离核心通过 `--kv-transfer-config` 配置。
- 常见 connector：
  - `P2pNcclConnector`
  - `NixlConnector`
  - `MooncakeConnector`
- `vllm/config/kv_transfer.py` 注释中写明：
  - `kv_rank`: 典型值 `0` 为 prefill，`1` 为 decode
  - `Currently only 1P1D is supported.`

尽管 repo 中有 `XpYd` 示例，当前配置层面最明确、最保守的支持边界仍然是 **1P1D**。

---

## 远程机器硬件与现状检查结果

### 两台机器硬件几乎完全对称

两台机器均为：

- 8 × `NVIDIA B300 SXM6 AC`
- 单卡显存：`275040 MiB`
- CPU: `Intel(R) Xeon(R) 6767P`
- 双路 64C，共 128 物理核 / 256 线程
- 系统内存约 `3.9 TiB`

### 网络

两台机器都同时具备：

- 管理 / 业务面地址：
  - A: `10.12.11.6`
  - B: `10.12.11.5`
- 多张高性能 rail 网卡：
  - A: `100.82.0.11`, `100.82.4.11`, ... `100.82.28.11`
  - B: `100.82.0.10`, `100.82.4.10`, ... `100.82.28.10`

这意味着：

- 两机有很强的跨机互联条件。
- 若目标是吞吐优先，跨机 NCCL / P2P 路线具备现实可行性。

### 当前部署形态

两台机器 `/data/docker-compose.yaml` 完全一致，都是一个单实例 vLLM 服务：

- 镜像：`unity-cn-registry.cn-shanghai.cr.aliyuncs.com/ai/vllm-openai:glm5-cu130-nightly-transformers-git`
- `network_mode: host`
- `ipc: host`
- `devices: nvidia.com/gpu=all`
- 命令核心：

```yaml
command: >
  /data/GLM-5-FP8
  --tensor-parallel-size 8
  --tool-call-parser glm47
  --reasoning-parser glm45
  --enable-auto-tool-choice
  --served-model-name glm-5-fp8
```

说明当前是：

- **单实例**
- **TP=8**
- **占满整机 8 张卡**

### 停止当前容器后 GPU 状态

已按用户要求停止两边当前 docker compose 服务，结果：

- A: 8 张 GPU 全部释放，显存使用 `0 MiB`
- B: 8 张 GPU 全部释放，显存使用 `0 MiB`

这说明当前可以进行全量重构式 PD 部署实验。

---

## 模型权重规模判断

两台机器上 `/data/GLM-5-FP8` 检查结果一致：

- 目录总大小：`705G`
- 权重分片：`model-00001-of-00142.safetensors` 到 `model-00142-of-00142.safetensors`
- 还有：
  - `config.json`
  - `generation_config.json`
  - `tokenizer.json`
  - `tokenizer_config.json`
  - `model.safetensors.index.json`

结论：

- 这是一个**非常大的模型**。
- 单机 TP=8 是合理现状。
- 如果做跨机 PD，本质上是把**两整台 8 卡机器**分别用于 prefill 与 decode，而不是“拆一点资源出来做试验”。
- 这种配置对 connector 和跨机传输吞吐的要求很高。

---

## 方案目标变化后的重新评估

### 之前的稳妥建议

如果目标是：

- 最少改动
- 最低接入复杂度
- 更偏稳定性与调试友好

那么优先会偏向：

- `NixlConnector`
- 1P1D
- A 做 Prefill，B 做 Decode

### 但当前用户目标是“极致吞吐”

在这个前提下，且你已确认：

- 同 DC
- 带宽好
- NCCL tests 好

则推荐顺序需要调整为：

## 新推荐顺序

1. **首选：`P2pNcclConnector` 的跨机 1P1D**
2. 次选：`NixlConnector` 的跨机 1P1D
3. 暂不建议第一版上 `MooncakeConnector`

---

## 为什么吞吐优先时应首选 P2pNcclConnector

### 1. 你的网络/NCCL 前提已经满足了它最关键的风险条件

`P2pNcclConnector` 的主要顾虑通常是：

- 跨机 NCCL 通信是否稳定
- 拓扑是否合适
- 带宽是否会成为瓶颈

而你已经说明这些都验证良好，因此它从“风险较高方案”转变成了“更值得优先试”的方案。

### 2. 你的目标是极致吞吐，不是优先工程可维护性

一般来说：

- `NixlConnector` 更偏通用、异步、基础设施友好
- `P2pNcclConnector` 更偏极限性能路径

既然你追求的是吞吐上限，那么优先尝试 `P2pNcclConnector` 更符合目标函数。

### 3. 你是整机对整机，不是零碎卡拼接

当前是：

- A 整机 8 卡
- B 整机 8 卡

这非常适合做：

- 一台完整 prefill island
- 一台完整 decode island

在这种“整机隔离、跨机互联强”的场景下，`P2pNcclConnector` 的收益更可能被放大。

---

## 最推荐方案

# 方案：跨机 1P1D + P2pNcclConnector

### 角色划分

- **Remote A / ecs-chengfenglin-5979** → Prefill
- **Remote B / ecs-chengfenglin-64b9** → Decode

### 角色理由

- 两机硬件对称，任选都可。
- A 先作为 Prefill 只是为了便于定义统一入口与部署顺序。
- 若后续压测发现 decode 压力分布更适合反向放置，可以交换角色。

### 建议的基本拓扑

- A 提供 prefill vLLM API
- B 提供 decode vLLM API
- 前面放一个 proxy / router
- client 只访问 proxy
- proxy 负责：
  1. 请求先发给 prefill
  2. prefill 完成首阶段
  3. decode 继续生成

---

## 为什么仍然建议先从 1P1D 开始

即使你追求吞吐，我仍然建议：

- **第一阶段先做 1P1D 的 P2P NCCL 跑通与压测**
- 不要一开始就直接上更复杂的 `XpYd`

原因：

1. `vllm/config/kv_transfer.py` 当前仍明确写着 `Currently only 1P1D is supported.`
2. `XpYd` 虽有示例，但更像实验和扩展示例，未必是最稳的第一步。
3. 你这个模型体量很大，先确认：
   - 首 token 行为
   - KV 传输稳定性
   - decode 续跑正确性
   - 吞吐收益
   再做拓扑扩展更合理。

因此建议路径：

- **第 1 步：P2pNcclConnector 1P1D**
- **第 2 步：压测验证收益**
- **第 3 步：若收益明确，再评估是否上 XpYd**

---

## 连接器推荐排序

### 第一选择：P2pNcclConnector

适用原因：

- 同 DC
- NCCL 通路已验证
- 吞吐优先
- 两机整机隔离、资源充足

建议配置关键点：

- prefill: `kv_role="kv_producer"`, `kv_rank=0`
- decode: `kv_role="kv_consumer"`, `kv_rank=1`
- `kv_parallel_size=2`
- 两端 `kv_port` 分别配置
- 使用 proxy 串联服务

### 第二选择：NixlConnector

作为备选/回退方案：

- 如果 P2P NCCL 在真实长跑压测中不稳定
- 或镜像/运行时对 P2P NCCL 配置不够完善
- 或出现复杂的跨机 rendezvous / 通道初始化问题

则回退到 NIXL。

### 暂不建议第一版用 MooncakeConnector

原因：

- 接入链路更复杂
- 运行时依赖更多
- 在你的目标函数下，不是首选

---

## 网络 IP 选择建议

### 第一阶段建议

先用更简单明确的管理/业务面 IP：

- A: `10.12.11.6`
- B: `10.12.11.5`

原因：

- 简化初次部署
- 易于排障
- 先验证 PD 行为本身

### 第二阶段优化

如果 P2P NCCL 1P1D 跑通且需要继续榨吞吐，可以尝试：

- 绑定到 `100.82.*` rail 网络
- 做更细的 NCCL / NIC 选择优化
- 将 proxy 与传输路径拆开

---

## 端口建议（示例）

### Prefill on A

- API: `8100`
- KV port: `14579`
- Proxy rendezvous port: `30001`

### Decode on B

- API: `8200`
- KV port: `14580`
- Proxy rendezvous port: `30001`

### Client-facing proxy

- 灰度阶段：`8001`
- 正式切换：`8000`

---

## 吞吐优先下的部署建议

### 推荐的第一轮实验形态

- A 全机 8 卡：prefill TP=8
- B 全机 8 卡：decode TP=8
- connector: `P2pNcclConnector`
- 拓扑：1P1D

这不是节省资源的方案，而是：

- 用 16 张 B300 把 prefill 与 decode 彻底隔离
- 减少 decode 被 prefill 抢占
- 争取更高的稳定吞吐上限

### 这种方案的预期收益

在请求足够长、并发足够高时，理论上更可能获得：

- 更稳定的 decode token throughput
- 更少的 prefill / decode 互相干扰
- 更好的高并发长文本吞吐表现

### 但要明确

PD 分离并不是“天然增加总吞吐”的银弹。它更常见的收益机制是：

- 让两个阶段各自独立调度
- 降低 phase interference
- 在特定 workload 下提升系统有效吞吐

因此你必须通过压测验证：

- 你的真实请求分布是否适合 PD
- 你的 prompt / output 长度比是否适合 PD
- P2P NCCL 传输开销是否被收益覆盖

---

## 最终结论

在本次更新后的前提下：

- 你追求**极致吞吐**
- 两台机器在**同一 DC**
- **网络带宽和 NCCL tests 都验证良好**
- 当前模型体量巨大（`/data/GLM-5-FP8` 约 `705G`），适合整机对整机部署

因此：

# 最推荐方案

**跨机 1P1D + `P2pNcclConnector`**

具体建议：

- A (`ecs-chengfenglin-5979`) 做 **Prefill**
- B (`ecs-chengfenglin-64b9`) 做 **Decode**
- 使用 `P2pNcclConnector`
- 第一阶段先做 **1P1D**，不要一步跳到更复杂的 XpYd
- 如果 1P1D 压测结果确认收益显著，再扩展到更复杂拓扑

---

## 备选结论

如果后续实际验证中发现：

- P2P NCCL 的长时间稳定性不如预期
- 线上部署复杂度过高
- 或特定错误难以快速排除

那么备用方案是：

- 保持 1P1D 拓扑不变
- connector 切换为 `NixlConnector`

---

## 下一步建议

下一步应产出：

1. 两台机器的 **P2pNcclConnector 1P1D 启动命令**
2. 两边的 **docker-compose 改造版**
3. 一个 **proxy 启动脚本**
4. 一套 **压测与回退方案**

这样就可以进入真正的实验部署阶段。
