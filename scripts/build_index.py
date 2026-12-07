"""Build an index from EnterpriseRAG-Bench.

Examples
  # fast: all gold docs + random distractors, 50k docs total
  python scripts/build_index.py --bench-root ../EnterpriseRAG-Bench --max-docs 50000 \
      --chunking structure --out indexes/structure-50k
  # BM25 only (no GPU / no model download needed)
  python scripts/build_index.py --bench-root ../EnterpriseRAG-Bench --no-dense --out indexes/bm25
"""
import argparse
import time

from esearch.loader import BenchmarkData
from esearch.pipeline import IndexConfig, build_index

p = argparse.ArgumentParser()
p.add_argument("--bench-root", required=True)
p.add_argument("--out", required=True)
p.add_argument("--max-docs", type=int, default=50000, help="0 = full corpus")
p.add_argument("--chunking", choices=["fixed", "structure"], default="structure")
p.add_argument("--chunk-size", type=int, default=200)
p.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
p.add_argument("--vector-store", default="numpy", help="numpy | qdrant | http://localhost:6333")
p.add_argument("--no-dense", action="store_true")
a = p.parse_args()

data = BenchmarkData(a.bench_root)
ids = data.select_doc_ids(a.max_docs or None)
print(f"indexing {len(ids)} documents ...")
t0 = time.time()
cfg = IndexConfig(a.chunking, a.chunk_size, a.embed_model, a.vector_store)
out = build_index(data.iter_documents(ids), a.out, cfg, dense=not a.no_dense)
print(f"done in {time.time() - t0:.0f}s -> {out}")
print((out / "meta.json").read_text())
