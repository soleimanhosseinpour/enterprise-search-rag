"""Load EnterpriseRAG-Bench documents and questions.

The benchmark repo (https://github.com/onyx-dot-app/EnterpriseRAG-Bench) ships
`generated_data/uuid_index.json` mapping each `dsid_*` to a file under
`generated_data/sources/<source_type>/...`. Files are JSON (Slack threads,
emails, tickets, ...) or Markdown (Confluence / Drive pages).
"""
from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path

from .types import Document

TITLE_KEYS = ("title", "subject", "name", "summary", "channel")
SKIP_KEYS = {"thread_ts", "first_message_ts", "last_message_ts"}


def _flatten(value, prefix: str = "") -> list[str]:
    """Turn nested JSON into 'key: value' lines so every field is searchable."""
    lines: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in SKIP_KEYS:
                continue
            key = f"{prefix}{k}"
            if isinstance(v, (dict, list)):
                lines.extend(_flatten(v, prefix=f"{key}."))
            else:
                lines.append(f"{key}: {v}")
    elif isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            lines.append(f"{prefix.rstrip('.')}: {', '.join(map(str, value))}")
        else:
            for v in value:
                lines.extend(_flatten(v, prefix=prefix))
                lines.append("")
    else:
        lines.append(f"{prefix.rstrip('.')}: {value}")
    return lines


def parse_file(path: Path, doc_id: str, source: str) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem.replace("-", " ")
    if path.suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return Document(doc_id, source, title, raw, str(path))
        if isinstance(data, dict):
            for k in TITLE_KEYS:
                if isinstance(data.get(k), str) and data[k].strip():
                    title = data[k].strip()
                    break
        text = "\n".join(_flatten(data))
    else:
        text = raw
        for line in raw.splitlines():
            if line.strip():
                title = line.lstrip("# ").strip()[:200]
                break
    return Document(doc_id=doc_id, source=source, title=title, text=text, path=str(path))


class BenchmarkData:
    def __init__(self, bench_root: str | Path):
        self.root = Path(bench_root)
        self.gen = self.root / "generated_data"
        index_path = self.gen / "uuid_index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"{index_path} not found. Clone https://github.com/onyx-dot-app/EnterpriseRAG-Bench "
                "and pass its path with --bench-root."
            )
        self.index: dict[str, str] = json.loads(index_path.read_text())

    def questions(self, include_extra: bool = False) -> list[dict]:
        files = ["questions.jsonl"] + (["extra_questions.jsonl"] if include_extra else [])
        out: list[dict] = []
        for f in files:
            with open(self.root / f, encoding="utf-8") as fh:
                out.extend(json.loads(line) for line in fh if line.strip())
        return out

    def select_doc_ids(self, max_docs: int | None, seed: int = 13) -> list[str]:
        """All gold documents + random distractors up to `max_docs`.

        A subset keeps indexing fast on a laptop/Colab while still forcing the
        retriever to find needles among many look-alike documents. Use
        max_docs=None to index the full ~512k-document corpus.
        """
        all_ids = list(self.index)
        if max_docs is None or max_docs >= len(all_ids):
            return all_ids
        gold = {d for q in self.questions() for d in q.get("expected_doc_ids", [])}
        gold &= set(self.index)
        rest = [d for d in all_ids if d not in gold]
        random.Random(seed).shuffle(rest)
        return sorted(gold) + rest[: max(0, max_docs - len(gold))]

    def iter_documents(self, doc_ids: list[str]) -> Iterator[Document]:
        for doc_id in doc_ids:
            rel = self.index[doc_id]
            source = rel.split("/", 1)[0]
            path = self.gen / "sources" / rel
            if not path.exists():
                continue
            yield parse_file(path, doc_id, source)
