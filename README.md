# inferqueue

Dynamic micro-batching and fair-share inference scheduler with token-budget admission control.

## Problem Statement

Serving bursty, mixed-length AI inference requests over naive FIFO queues causes head-of-line blocking, tenant starvation, and out-of-memory failures.

## Why This Project Exists

`inferqueue` implements a Deficit Round-Robin (DRR) multi-tenant scheduler, token-budget dynamic micro-batching, and KV-cache block admission control in pure Python `asyncio`.

## Key Features

- **Deficit Round-Robin (DRR) Fairness**: Prevents heavy-prompt tenants from starving low-latency tenants.
- **Dynamic Micro-Batching**: Coalesces requests up to `max_batch_size`, `max_batch_tokens`, or `max_wait_s`.
- **KV-Cache Admission Control**: Tracks block allocation and rejects unservable requests upfront with `AdmissionRejectedError`.

## Architecture Diagram

```mermaid
flowchart LR
    Req[Incoming Requests] --> Adm[Admission Control: Queue Depth + KV-Cache]
    Adm --> DRR[Deficit Round-Robin Tenant Queues]
    DRR --> Batch[Token-Budget Micro-Batcher]
    Batch --> Worker[Async Batch Inference Fn]
    Worker --> Release[KV-Cache Block Release]
```

## How It Works Internally

`submit()` checks queue depth and `KVCacheAllocator.can_allocate()` before enqueuing into per-tenant queues. The background loop waits `max_wait_s`, pops a token-bounded DRR batch, allocates KV blocks, runs `batch_fn`, and releases blocks in `finally`.

## Technology Stack

- Python 3.12+ (`asyncio`)

## Quick Start

```bash
PYTHONPATH=src python -m inferqueue.cli demo
```

## Installation

```bash
pip install -e .
```

## Configuration

See [`.env.example`](.env.example).

## Usage Examples

```python
import asyncio
from inferqueue import InferenceScheduler

async def main():
    sched = InferenceScheduler(lambda reqs: asyncio.sleep(0, result=[r.payload for r in reqs]))
    sched.start()
    print(await sched.submit("r1", "tenant-a", "hello"))
    await sched.stop()

asyncio.run(main())
```

## API Reference

- `InferenceScheduler(batch_fn, max_batch_size=8, max_batch_tokens=2048, max_wait_s=0.01, max_queue_depth=256, drr_quantum=256, kv_cache=None)`
- `KVCacheAllocator(total_blocks=256, tokens_per_block=16)`

## Testing Instructions

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Performance Benchmarks

Measured locally on Python 3.12 (`benchmarks/bench_inferqueue.py`, 400 concurrent requests across 4 tenants, `max_batch_size=16`):

- **Throughput**: `400` requests in `25` batches in `16.22 ms` (`24,656 req/s`)

## Design Decisions & Engineering Trade-offs

- **DRR + upfront KV admission** ([ADR 0001](docs/adr/0001-drr-admission.md)): Protects tail latency and prevents OOMs at the cost of fast-failing bursty requests when capacity is full.

## Known Limitations

- Single-process scheduler; HTTP/gRPC serving frontend is planned.

## Roadmap

- Continuous iteration-level preemption
- Prometheus latency & batch-utilization exporter

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
