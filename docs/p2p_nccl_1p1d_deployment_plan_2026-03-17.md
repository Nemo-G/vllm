# Cross-machine P2P NCCL 1P1D Deployment Plan (2026-03-17)

## Scope

This document turns the earlier PD analysis into an executable deployment plan for the two inspected machines.

Hosts:

- **Prefill host (A)**: `ecs-chengfenglin-5979`
  - SSH: `ssh -A -p 8091 root@101.89.57.74`
  - service IP: `10.12.11.6`
- **Decode host (B)**: `ecs-chengfenglin-64b9`
  - SSH: `ssh -A -p 8090 root@101.89.57.74`
  - service IP: `10.12.11.5`

Constraints / assumptions:

- Goal is **maximum throughput**.
- Both machines are in the **same DC**.
- Bandwidth and **NCCL tests have already been verified to be good**.
- Current online containers have already been stopped and all GPUs are free.
- Model directory on both machines: `/data/GLM-5-FP8`
- Model size is approximately **705G**, with **142 safetensors shards**.

---

## Recommended topology

## Final recommendation

Use:

- **cross-machine 1P1D**
- **`P2pNcclConnector`**
- **A = Prefill**
- **B = Decode**
- **one proxy process** in front of both backends

This is the best first deployment for your environment because:

1. It aligns with the throughput-first objective.
2. It exploits your already-validated NCCL path.
3. It fully isolates prefill and decode onto separate 8-GPU islands.
4. It stays within the most explicit support boundary currently visible in `vllm/config/kv_transfer.py` (`Currently only 1P1D is supported`).

---

## Why not start with XpYd

Even though repo examples include XpYd-style scripts, this plan intentionally starts with 1P1D because:

- it is simpler to validate correctness and throughput delta;
- it reduces the number of moving parts in the first production experiment;
- config-level support in the repo is still most clearly documented for 1P1D;
- this model is extremely large, so debugging should be minimized in the first rollout.

If 1P1D proves beneficial under your real workload, you can later evaluate:

- 1P2D / 1P3D
- 2P1D
- rail-network pinning
- multi-island topologies

---

## Ports and addresses

### Backend ports

Prefill host A:

- HTTP API: `8100`
- KV port: `14579`

Decode host B:

- HTTP API: `8200`
- KV port: `14580`

### Proxy ports

- ZMQ rendezvous / ping port: `30001`
- External serving port:
  - canary: `8001`
  - production cutover: `8000`

### Initial IP choice

Use the simpler service IPs first:

- prefill host: `10.12.11.6`
- decode host: `10.12.11.5`
- proxy host: `10.12.11.6`

Rationale:

- easier validation;
- easier logs and troubleshooting;
- avoids introducing NIC-pinning variables into the first experiment.

After the path is proven, you can benchmark whether moving some control/data path to `100.82.*` rail IPs gives a measurable benefit.

---

## Connector config

### Prefill node config

```json
{
  "kv_connector": "P2pNcclConnector",
  "kv_role": "kv_producer",
  "kv_rank": 0,
  "kv_parallel_size": 2,
  "kv_buffer_size": "1e9",
  "kv_port": "14579",
  "kv_connector_extra_config": {
    "proxy_ip": "10.12.11.6",
    "proxy_port": "30001",
    "http_ip": "10.12.11.6",
    "http_port": "8100",
    "send_type": "PUT_ASYNC",
    "nccl_num_channels": "16"
  }
}
```

### Decode node config

```json
{
  "kv_connector": "P2pNcclConnector",
  "kv_role": "kv_consumer",
  "kv_rank": 1,
  "kv_parallel_size": 2,
  "kv_buffer_size": "8e9",
  "kv_port": "14580",
  "kv_connector_extra_config": {
    "proxy_ip": "10.12.11.6",
    "proxy_port": "30001",
    "http_ip": "10.12.11.5",
    "http_port": "8200",
    "send_type": "PUT_ASYNC",
    "nccl_num_channels": "16"
  }
}
```

### Notes

- `kv_parallel_size=2` is required for `P2pNcclConnector`.
- `kv_rank=0` should be assigned to prefill and `kv_rank=1` to decode.
- `proxy_ip` should point to the proxy host.
- `http_port` must match the backend's actual HTTP serving port.
- `send_type=PUT_ASYNC` is the most throughput-oriented starting point and is also used in repo examples.
- `nccl_num_channels=16` is taken from the repo's XpYd example as a reasonable throughput-oriented starting value.

---

## Compose templates

These templates are intended as first-pass deployment manifests. They are not yet written to the remotes in this step; they are the recommended content.

## A. Prefill compose

Suggested file: `/data/docker-compose.prefill-p2pnccl.yaml`

```yaml
services:
  vllm-glm5-prefill:
    image: unity-cn-registry.cn-shanghai.cr.aliyuncs.com/ai/vllm-openai:glm5-cu130-nightly-transformers-git
    container_name: vllm-glm5-prefill
    network_mode: "host"
    ipc: "host"
    shm_size: "32g"
    devices:
      - nvidia.com/gpu=all
    volumes:
      - /data:/data
      - /data/sglang-cache:/root/.cache/deepgemm
    environment:
      VLLM_CACHE_ROOT: "/root/.cache/deepgemm"
      FLASHINFER_CACHE_DIR: "/root/.cache/deepgemm"
      NCCL_DEBUG: "WARN"
    command: >
      /data/GLM-5-FP8
      --host 0.0.0.0
      --port 8100
      --tensor-parallel-size 8
      --tool-call-parser glm47
      --reasoning-parser glm45
      --enable-auto-tool-choice
      --served-model-name glm-5-fp8-prefill
      --kv-transfer-config '{"kv_connector":"P2pNcclConnector","kv_role":"kv_producer","kv_rank":0,"kv_parallel_size":2,"kv_buffer_size":"1e9","kv_port":"14579","kv_connector_extra_config":{"proxy_ip":"10.12.11.6","proxy_port":"30001","http_ip":"10.12.11.6","http_port":"8100","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}'
```

## B. Decode compose

Suggested file: `/data/docker-compose.decode-p2pnccl.yaml`

```yaml
services:
  vllm-glm5-decode:
    image: unity-cn-registry.cn-shanghai.cr.aliyuncs.com/ai/vllm-openai:glm5-cu130-nightly-transformers-git
    container_name: vllm-glm5-decode
    network_mode: "host"
    ipc: "host"
    shm_size: "32g"
    devices:
      - nvidia.com/gpu=all
    volumes:
      - /data:/data
      - /data/sglang-cache:/root/.cache/deepgemm
    environment:
      VLLM_CACHE_ROOT: "/root/.cache/deepgemm"
      FLASHINFER_CACHE_DIR: "/root/.cache/deepgemm"
      NCCL_DEBUG: "WARN"
    command: >
      /data/GLM-5-FP8
      --host 0.0.0.0
      --port 8200
      --tensor-parallel-size 8
      --tool-call-parser glm47
      --reasoning-parser glm45
      --enable-auto-tool-choice
      --served-model-name glm-5-fp8-decode
      --kv-transfer-config '{"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer","kv_rank":1,"kv_parallel_size":2,"kv_buffer_size":"8e9","kv_port":"14580","kv_connector_extra_config":{"proxy_ip":"10.12.11.6","proxy_port":"30001","http_ip":"10.12.11.5","http_port":"8200","send_type":"PUT_ASYNC","nccl_num_channels":"16"}}'
```

---

## Proxy placement

### Recommendation

Run the proxy on host A first.

Reasons:

- the client path naturally enters through prefill first;
- simpler to keep proxy and prefill on the same host initially;
- keeps the control-plane endpoint centralized.

### Proxy command

Repo proxy file:

- `/home/nemo/vllm/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py`

Recommended canary command on A:

```bash
python3 /home/nemo/vllm/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py \
  --port 8001 \
  --prefill-url http://10.12.11.6:8100 \
  --decode-url http://10.12.11.5:8200 \
  --kv-host 10.12.11.6 \
  --prefill-kv-port 14579 \
  --decode-kv-port 14580
```

### Important implementation detail

The proxy currently constructs request IDs like this:

- `___prefill_addr_<kv_host>:<prefill_kv_port>___decode_addr_<kv_host>:<decode_kv_port>_<uuid>`

So with the current proxy implementation, `--kv-host` is a **single host value** applied to both KV endpoints.

This matters because in a true cross-machine setup you likely need:

- prefill KV addr = `10.12.11.6:14579`
- decode KV addr = `10.12.11.5:14580`

Therefore:

## Required proxy adjustment for correct cross-machine operation

The current proxy script should be adjusted to accept:

- `--prefill-kv-host`
- `--decode-kv-host`

and construct:

```text
___prefill_addr_10.12.11.6:14579___decode_addr_10.12.11.5:14580_<uuid>
```

Without this change, the stock proxy is best suited to the single-host example and is not ideal for a clean cross-machine production setup.

---

## Required proxy patch

Recommended change in `benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py`:

### New CLI args

- `--prefill-kv-host`
- `--decode-kv-host`

### Replace this logic

Current:

```python
PREFILL_KV_ADDR = f"{args.kv_host}:{args.prefill_kv_port}"
DECODE_KV_ADDR = f"{args.kv_host}:{args.decode_kv_port}"
```

With:

```python
PREFILL_KV_ADDR = f"{args.prefill_kv_host}:{args.prefill_kv_port}"
DECODE_KV_ADDR = f"{args.decode_kv_host}:{args.decode_kv_port}"
```

### Updated invocation after patch

```bash
python3 /home/nemo/vllm/benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py \
  --port 8001 \
  --prefill-url http://10.12.11.6:8100 \
  --decode-url http://10.12.11.5:8200 \
  --prefill-kv-host 10.12.11.6 \
  --prefill-kv-port 14579 \
  --decode-kv-host 10.12.11.5 \
  --decode-kv-port 14580
```

---

## Deployment order

Recommended order:

1. Start prefill on A.
2. Wait for `http://10.12.11.6:8100/v1/models`.
3. Start decode on B.
4. Wait for `http://10.12.11.5:8200/v1/models`.
5. Start proxy on A on `8001`.
6. Send canary traffic to proxy.
7. Benchmark.
8. If stable, cut over proxy to `8000`.

---

## Validation checklist

### Backend health

```bash
curl http://10.12.11.6:8100/v1/models
curl http://10.12.11.5:8200/v1/models
```

### Proxy health

```bash
curl http://10.12.11.6:8001/v1/models
```

If `/v1/models` is not exposed by the proxy, use an actual completion request instead.

### Smoke request

```bash
curl -X POST http://10.12.11.6:8001/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5-fp8-prefill",
    "prompt": "San Francisco is a",
    "max_tokens": 32,
    "temperature": 0
  }'
```

### Logs to inspect

On A / prefill:

- request accepted
- P2P NCCL engine init
- ping/proxy registration
- prefill completion

On B / decode:

- request pickup
- KV receive / read
- decode stream continuation

On proxy:

- prefill request completed
- decode request streamed
- any timeout / routing error

---

## Throughput benchmark plan

After smoke validation, benchmark in phases:

### Phase 1: short correctness

- low concurrency
- short prompts
- short outputs
- verify no functional regressions

### Phase 2: representative workload

Use your real request distribution, especially:

- prompt length distribution
- output length distribution
- concurrency shape
- burstiness

### Phase 3: throughput saturation

Increase concurrency until:

- aggregate token throughput plateaus;
- tail latency becomes unacceptable; or
- KV transfer becomes the visible bottleneck.

### Metrics to compare with the old monolithic TP=8 service

Compare against the previous single-instance baseline on each of:

- requests/sec
- output tokens/sec
- total tokens/sec
- TTFT
- ITL / tail ITL
- GPU utilization symmetry
- stability over long runs

The deployment should only be considered a success if the new PD system improves the throughput objective under your actual workload, not just under synthetic examples.

---

## Rollback plan

If the PD deployment does not beat the existing baseline or has correctness/stability issues:

1. Stop proxy.
2. Stop prefill and decode containers.
3. Restore original `/data/docker-compose.yaml` on both machines.
4. Bring both original services back up.
5. Verify `:8000` on both hosts again.

Since the original containers have already been stopped, rollback is straightforward as long as the original compose file is preserved.

---

## Final recommendation summary

For your environment, the best next step is:

- deploy **cross-machine 1P1D**;
- use **`P2pNcclConnector`**;
- use **A as prefill** and **B as decode**;
- patch the proxy for distinct prefill/decode KV hosts;
- canary first on `8001`;
- benchmark against the original TP=8 monolith;
- only then decide whether to proceed to more complex XpYd topologies.
