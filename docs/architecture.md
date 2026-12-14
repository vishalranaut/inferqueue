# Architecture Overview

```mermaid
flowchart LR
    Req[Incoming Requests] --> Adm[Admission Control: Queue Depth + KV-Cache]
    Adm --> DRR[Deficit Round-Robin Tenant Queues]
    DRR --> Batch[Token-Budget Micro-Batcher]
    Batch --> Worker[Async Batch Inference Fn]
    Worker --> Release[KV-Cache Block Release]
```
