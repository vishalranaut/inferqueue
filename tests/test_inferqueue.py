"""Tests for InferQueue dynamic micro-batching, DRR fairness, and KV-cache admission control."""
import asyncio
import unittest

from inferqueue import AdmissionRejectedError, InferenceScheduler, KVCacheAllocator


class TestInferQueue(unittest.IsolatedAsyncioTestCase):
    async def test_dynamic_microbatching_and_kv_release(self) -> None:
        batch_sizes: list[int] = []

        async def infer(reqs):
            batch_sizes.append(len(reqs))
            return [r.payload * 2 for r in reqs]

        sched = InferenceScheduler(infer, max_batch_size=4, max_wait_s=0.01)
        sched.start()
        try:
            res = await asyncio.gather(*(sched.submit(f"r{i}", "t1", i) for i in range(8)))
            self.assertEqual(res, [i * 2 for i in range(8)])
            self.assertTrue(any(sz > 1 for sz in batch_sizes))
            self.assertEqual(sched.kv_cache.used_blocks, 0)
        finally:
            await sched.stop()

    async def test_drr_prevents_heavy_tenant_starvation(self) -> None:
        served_order: list[str] = []

        async def infer(reqs):
            for r in reqs:
                served_order.append(r.tenant_id)
            return [True for _ in reqs]

        sched = InferenceScheduler(infer, max_batch_size=2, max_wait_s=0.005, drr_quantum=128)
        sched.start()
        try:
            heavy = [sched.submit(f"h{i}", "heavy", i, prompt_tokens=64, max_new_tokens=64) for i in range(4)]
            light = [sched.submit(f"l{i}", "light", i, prompt_tokens=32, max_new_tokens=32) for i in range(2)]
            await asyncio.gather(*(heavy + light))
            # Light tenant should appear early via DRR round-robin, not strictly after all heavy requests
            self.assertIn("light", served_order[:4])
        finally:
            await sched.stop()

    async def test_admission_control_backpressure(self) -> None:
        kv = KVCacheAllocator(total_blocks=2, tokens_per_block=16)
        sched = InferenceScheduler(lambda r: asyncio.sleep(0), kv_cache=kv, max_queue_depth=10)
        with self.assertRaises(AdmissionRejectedError):
            await sched.submit("big", "t1", "x", prompt_tokens=100, max_new_tokens=100)


if __name__ == "__main__":
    unittest.main()
