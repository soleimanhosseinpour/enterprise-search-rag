"""Load-test the deployed API and report P50/P95/P99 latency.

  python scripts/load_test.py --url http://localhost:8000 --bench-root ../EnterpriseRAG-Bench \
      --n 200 --concurrency 8
"""
import argparse
import asyncio
import json
import random
import time

import httpx

from esearch.eval.metrics import percentiles
from esearch.loader import BenchmarkData

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--bench-root", required=True)
p.add_argument("--n", type=int, default=100)
p.add_argument("--concurrency", type=int, default=4)
a = p.parse_args()

questions = [q["question"] for q in BenchmarkData(a.bench_root).questions()]
random.Random(0).shuffle(questions)
questions = (questions * (a.n // len(questions) + 1))[: a.n]


async def main():
    sem = asyncio.Semaphore(a.concurrency)
    lat, errors = [], 0

    async def one(client, q):
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            r = await client.post(f"{a.url}/ask", json={"question": q}, timeout=120)
            if r.status_code != 200:
                errors += 1
            lat.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(one(client, q) for q in questions))
    wall = time.perf_counter() - t0
    print(json.dumps({"requests": a.n, "concurrency": a.concurrency, "errors": errors,
                      "throughput_rps": a.n / wall, **percentiles(lat)}, indent=2))


asyncio.run(main())
