"""CLI for InferQueue."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .scheduler import InferenceScheduler


async def _demo() -> dict:
    async def batch_infer(reqs):
        return [f"resp:{r.payload}" for r in reqs]

    sched = InferenceScheduler(batch_infer, max_batch_size=4, max_wait_s=0.005)
    sched.start()
    try:
        tasks = [sched.submit(f"r{i}", f"t{i%2}", f"prompt-{i}") for i in range(8)]
        outs = await asyncio.gather(*tasks)
        return {"responses": len(outs), "batches_executed": sched.batches_executed, "kv_used_after": sched.kv_cache.used_blocks}
    finally:
        await sched.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inferqueue")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    sub.add_parser("demo")
    args = parser.parse_args(argv)
    if args.cmd == "health":
        print(json.dumps({"status": "ok", "service": "inferqueue"}))
        return 0
    if args.cmd == "demo":
        print(json.dumps(asyncio.run(_demo()), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
