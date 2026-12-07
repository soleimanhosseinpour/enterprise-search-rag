import json

from esearch.chunking import fixed_chunks, structure_chunks
from esearch.embeddings import HashingEmbedder
from esearch.eval.metrics import context_precision, context_recall, mrr, percentiles
from esearch.generate import ABSTAIN_TEXT, generate_answer, validate_citations
from esearch.llm import ScriptedLLM
from esearch.loader import parse_file
from esearch.pipeline import IndexConfig, RAGPipeline, build_index
from esearch.retrieval import reciprocal_rank_fusion
from esearch.types import Chunk, Document, ScoredChunk

DOCS = [
    Document("d1", "confluence", "PTO policy 2025",
             "# PTO policy\nEmployees get 20 days of paid time off per year.\n\n"
             "# Carry over\nUp to 5 unused days carry over to next year."),
    Document("d2", "slack", "eng-oncall", "maya: the pager rotation changes on Monday\n\n"
             "noah: who owns the KMS rotation job? sarah owns it."),
    Document("d3", "jira", "SUP-12 upload limit",
             "Multipart uploads are limited to 10 MiB per file and 50 MiB per request."),
]


def _sc(doc_id, i=0):
    return ScoredChunk(Chunk(f"{doc_id}#{i}", doc_id, "x", "t", "text"), 1.0)


def test_parse_json_flattens(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"title": "Hello", "body": {"owner": "sam"}, "tags": ["a", "b"]}))
    doc = parse_file(f, "dsid_1", "jira")
    assert doc.title == "Hello" and "body.owner: sam" in doc.text and "tags: a, b" in doc.text


def test_chunkers_cover_text():
    long = Document("d", "gmail", "T", " ".join(f"w{i}" for i in range(450)))
    fc = fixed_chunks(long, size=100, overlap=20)
    assert fc[0].text.startswith("[gmail] T") and "w449" in fc[-1].text
    sc = structure_chunks(DOCS[0], size=200)
    assert len(sc) == 1 and "Carry over" in sc[0].text


def test_rrf_prefers_items_in_both_lists():
    fused = reciprocal_rank_fusion([[_sc("a"), _sc("b")], [_sc("b"), _sc("c")]])
    assert fused[0].chunk.doc_id == "b"


def test_metrics():
    assert context_recall(["a", "b"], ["b", "z"]) == 0.5
    assert context_precision(["a", "b", "b"], ["b"]) == (1 / 2 + 2 / 3) / 2
    assert mrr(["x", "b"], ["b"]) == 0.5
    assert context_recall(["a"], []) is None
    assert percentiles([1, 2, 3, 4, 100])["p99_ms"] > 90


def test_citation_validation():
    assert validate_citations("Fact one [1]. Fact two [2].", 2) == []
    errs = validate_citations("No cite here. Bad [5].", 2)
    assert len(errs) == 2


def test_generation_retries_then_maps_doc_ids():
    hits = [_sc("d1"), _sc("d3")]
    llm = ScriptedLLM([
        json.dumps({"answerable": True, "answer": "Limit is 10 MiB."}),            # no citation
        json.dumps({"answerable": True, "answer": "Limit is 10 MiB per file [2]."}),
    ])
    text, cited, valid, abstained = generate_answer(llm, "upload limit?", hits)
    assert valid and not abstained and cited == ["d3"] and "[d3]" in text
    assert "rejected" in llm.calls[1]


def test_generation_abstains():
    llm = ScriptedLLM([json.dumps({"answerable": False, "answer": ""})])
    text, cited, _valid, abstained = generate_answer(llm, "q", [_sc("d1")])
    assert abstained and text == ABSTAIN_TEXT and cited == []


def test_end_to_end_hybrid(tmp_path):
    emb = HashingEmbedder()
    build_index(DOCS, tmp_path / "idx", IndexConfig(embed_model="hashing"), embedder=emb)
    llm = ScriptedLLM(fn=lambda prompt: json.dumps(
        {"answerable": True, "answer": "Each file may be up to 10 MiB [1]."}))
    pipe = RAGPipeline.from_index(tmp_path / "idx", llm=llm, mode="hybrid", rerank=None,
                                  embedder=emb, top_k=3)
    ans = pipe.answer("What is the multipart upload limit per file?")
    assert ans.contexts[0].chunk.doc_id == "d3"
    assert ans.cited_doc_ids == ["d3"] and ans.citation_valid
    assert {"retrieve_ms", "rerank_ms", "generate_ms", "total_ms"} <= set(ans.timings_ms)
