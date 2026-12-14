"""Throughput benchmark for InferQueue dynamic micro-batching."""
import asyncio
import time

from inferqueue import InferenceScheduler


async def main() -> None:
    async def infer(reqs):
        return [r.request_id for r in reqs]

    n = 400
    sched = InferenceScheduler(infer, max_batch_size=16, max_wait_s=0.002, max_queue_depth=1000)
    sched.start()
    try:
        t0 = time.perf_counter()
        await asyncio.gather(*(sched.submit(f"r{i}", f"t{i%4}", i) for i in range(n)))
        dt = time.perf_counter() - t0
        print(f"Scheduled {n} requests in {sched.batches_executed} batches in {dt*1000:.2f} ms ({n/dt:.0f} req/s)")
    finally:
        await sched.stop()


if __name__ == "__main__":
    asyncio.run(main())
