"""Dynamic micro-batching, Deficit Round-Robin tenant fairness, and KV-cache slot allocator."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


class AdmissionRejectedError(Exception):
    """Raised when queue depth or KV-cache memory budget is exceeded."""


@dataclass
class InferenceRequest:
    request_id: str
    tenant_id: str
    prompt_tokens: int
    max_new_tokens: int
    payload: Any
    created_at: float = field(default_factory=time.monotonic)
    future: asyncio.Future[Any] = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class KVCacheAllocator:
    """Simulates fixed-size KV-cache block allocation and reclamation."""

    def __init__(self, total_blocks: int = 256, tokens_per_block: int = 16) -> None:
        self.total_blocks = total_blocks
        self.tokens_per_block = tokens_per_block
        self.used_blocks = 0

    def blocks_needed(self, total_tokens: int) -> int:
        return max(1, (total_tokens + self.tokens_per_block - 1) // self.tokens_per_block)

    def can_allocate(self, total_tokens: int) -> bool:
        return self.used_blocks + self.blocks_needed(total_tokens) <= self.total_blocks

    def allocate(self, total_tokens: int) -> int:
        needed = self.blocks_needed(total_tokens)
        if self.used_blocks + needed > self.total_blocks:
            raise AdmissionRejectedError(
                f"KV-cache full: need {needed} blocks, {self.total_blocks - self.used_blocks} free"
            )
        self.used_blocks += needed
        return needed

    def release(self, blocks: int) -> None:
        self.used_blocks = max(0, self.used_blocks - blocks)


class InferenceScheduler:
    """Deficit Round-Robin + token-budget dynamic micro-batching inference scheduler."""

    def __init__(
        self,
        batch_fn: Callable[[list[InferenceRequest]], Awaitable[list[Any]]],
        *,
        max_batch_size: int = 8,
        max_batch_tokens: int = 2048,
        max_wait_s: float = 0.01,
        max_queue_depth: int = 256,
        drr_quantum: int = 256,
        kv_cache: KVCacheAllocator | None = None,
    ) -> None:
        self.batch_fn = batch_fn
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.max_wait_s = max_wait_s
        self.max_queue_depth = max_queue_depth
        self.drr_quantum = drr_quantum
        self.kv_cache = kv_cache or KVCacheAllocator()

        self._queues: dict[str, deque[InferenceRequest]] = {}
        self._deficits: dict[str, int] = {}
        self._active_tenants: deque[str] = deque()
        self._total_queued = 0
        self._wakeup = asyncio.Event()
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self.batches_executed = 0

    def start(self) -> None:
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        self._wakeup.set()
        if self._task is not None:
            await self._task

    async def submit(
        self,
        request_id: str,
        tenant_id: str,
        payload: Any,
        *,
        prompt_tokens: int = 64,
        max_new_tokens: int = 64,
    ) -> Any:
        if self._total_queued >= self.max_queue_depth:
            raise AdmissionRejectedError(f"Queue depth limit {self.max_queue_depth} reached")
        if any(not isinstance(n, int) or n < 0 for n in (prompt_tokens, max_new_tokens)):
            raise AdmissionRejectedError("Token counts must be nonnegative integers")
        total_tok = prompt_tokens + max_new_tokens
        if total_tok > self.max_batch_tokens:
            raise AdmissionRejectedError("Request exceeds the batch token limit")
        if not self.kv_cache.can_allocate(total_tok):
            raise AdmissionRejectedError("Insufficient KV-cache blocks for admission")

        req = InferenceRequest(
            request_id=request_id,
            tenant_id=tenant_id,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            payload=payload,
        )
        if tenant_id not in self._queues:
            self._queues[tenant_id] = deque()
            self._deficits[tenant_id] = 0
        if not self._queues[tenant_id]:
            self._active_tenants.append(tenant_id)
        self._queues[tenant_id].append(req)
        self._total_queued += 1
        self._wakeup.set()
        return await req.future

    def _pop_drr_batch(self) -> list[InferenceRequest]:
        batch: list[InferenceRequest] = []
        batch_tokens = 0
        spins = len(self._active_tenants)

        while self._active_tenants and len(batch) < self.max_batch_size and spins > 0:
            tid = self._active_tenants.popleft()
            q = self._queues[tid]
            if not q:
                spins -= 1
                continue
            self._deficits[tid] += self.drr_quantum
            took = False
            while q and len(batch) < self.max_batch_size:
                head = q[0]
                cost = head.prompt_tokens + head.max_new_tokens
                if cost > self._deficits[tid] and batch:
                    break
                if batch and (batch_tokens + cost) > self.max_batch_tokens:
                    break
                if cost > self._deficits[tid] and not batch:
                    # Allow single large request once deficit accumulates or force progress
                    self._deficits[tid] = max(self._deficits[tid], cost)
                q.popleft()
                self._deficits[tid] -= cost
                self._total_queued -= 1
                batch.append(head)
                batch_tokens += cost
                took = True
            if q:
                self._active_tenants.append(tid)
            else:
                self._deficits[tid] = 0
            if not took:
                spins -= 1
            else:
                spins = len(self._active_tenants)
        return batch

    async def _loop(self) -> None:
        while self._running or self._total_queued > 0:
            if self._total_queued == 0:
                self._wakeup.clear()
                if not self._running:
                    break
                await self._wakeup.wait()
                continue

            await asyncio.sleep(self.max_wait_s)
            batch = self._pop_drr_batch()
            if not batch:
                continue
            allocated: list[int] = []
            try:
                for r in batch:
                    allocated.append(self.kv_cache.allocate(r.prompt_tokens + r.max_new_tokens))
                outputs = await self.batch_fn(batch)
                self.batches_executed += 1
                for req, out in zip(batch, outputs):
                    if not req.future.done():
                        req.future.set_result(out)
            except Exception as exc:
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
            finally:
                for b in allocated:
                    self.kv_cache.release(b)
