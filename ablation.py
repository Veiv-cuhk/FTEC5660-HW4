"""FTEC5660 HW4, Task 5: the ablation study.

Runs the pipeline on public_test one component at a time, from the naive
Tutorial-7 baseline (B0) to the final system (V7), and prints the ablation
table used in README.md:

    python3 ablation.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import hw4

# ---------------------------------------------------------------- naive pieces

_WS_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")


def _ws_tokens(text: str) -> list[str]:
    """B0's tokeniser: lower-cased whitespace tokens (Tutorial 7)."""
    return re.findall(r"[A-Za-z]+|\d+", str(text).lower())


_NAIVE_CHUNKER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)


def naive_chunks(file_name: str, html: str, tables_to_text: bool) -> list[Document]:
    """B0/V1 chunking: the whole document as one text stream, split by a
    RecursiveCharacterTextSplitter, with the required metadata. V1 renders
    tables with table_to_text, B0 leaves them as get_text() number streams."""
    soup = hw4._soup_of(html)
    body = soup.body or soup
    meta = hw4._doc_meta(soup)
    if tables_to_text:
        blocks: list[tuple[str, str, bool]] = []
        hw4._walk_blocks(body, "", blocks)
        text = "\n\n".join(t for _, t, _ in blocks)
    else:
        text = re.sub(r"\s+", " ", body.get_text(" "))
    chunks = []
    for piece in _NAIVE_CHUNKER.split_text(text):
        piece = piece.strip()
        if not piece:
            continue
        chunks.append(Document(page_content=piece[: hw4.MAX_CHUNK_CHARS], metadata={
            "source": file_name,
            "company": meta["company"],
            "fiscal_year": meta["fiscal_year"],
            "doc_type": meta["doc_type"],
            "section": "",
            "table": False,
        }))
    return chunks


def build_index_for(chunks: list[Document], tokeniser, k1: float | None) -> Any:
    token_lists = [tokeniser(c.page_content) for c in chunks]
    bm25 = BM25Okapi(token_lists, k1=k1) if k1 is not None else BM25Okapi(token_lists)
    meta = []
    for c in chunks:
        m = c.metadata or {}
        meta.append({
            "key": hw4.company_key(m.get("company", "")),
            "doc_type": m.get("doc_type", ""),
            "fiscal_year": hw4.as_year(m.get("fiscal_year")),
            "source": m.get("source", ""),
            "section": hw4.squash(m.get("section", "")),
            "table": bool(m.get("table")),
        })
    return {"bm25": bm25, "chunks": chunks, "meta": meta}


NAIVE_PARSE = {"companies": [], "fiscal_year": None, "doc_type": "annual_report"}


def make_retrieve(level: int):
    """One retrieve() per rung of the ladder; each rung adds one component.

    L0 naive BM25 top-5 over the whole corpus, never []
    L1 = L0 + table_to_text (in the chunker)
    L2 = L1 + section-aware chunking with contextual headers (in the chunker)
    L3 = L2 + parse_query and metadata filtering
    L4 = L3 + letter/digit tokeniser, plural stemmer, synonyms, noise-token
         drop, k1=0.4
    L5 = L4 + per-company retrieval for comparisons (2+2, section-diverse)
    L6 = L5 + abstention (unknown company, uncovered year, answerability check)
    L7 = L6 + comparison second-slot upgrade to a table chunk of another
         section (= the final system)
    """

    def company_pool(index, key: str, doc_type: str, fiscal_year: int | None) -> list[int]:
        meta = index["meta"]
        pool = [i for i, m in enumerate(meta) if m["key"] == key]
        if doc_type in ("earnings_call", "research_report"):
            return [i for i in pool if meta[i]["doc_type"] == doc_type]
        pool = [i for i in pool if meta[i]["doc_type"] == "annual_report"]
        if fiscal_year is not None:
            years = hw4.REGISTRY.report_years.get(key, set())
            wanted = {fiscal_year} & years or {fiscal_year + 1} & years
            if not wanted:
                return []
            pool = [i for i in pool if meta[i]["fiscal_year"] in wanted]
        return pool

    def retrieve(index, question: str) -> list[Document]:
        if level >= 7:
            return hw4.retrieve(index, question)

        bm25: BM25Okapi = index["bm25"]
        meta, chunks = index["meta"], index["chunks"]
        parsed = hw4.parse_query(question) if level >= 3 else dict(NAIVE_PARSE)
        doc_type = parsed.get("doc_type") or "annual_report"
        fiscal_year = parsed.get("fiscal_year")
        known = []
        for name in parsed.get("companies") or []:
            key = hw4.company_key(name)
            if key in hw4.REGISTRY.companies:
                known.append(key)

        # abstention (from L6 on)
        if level >= 6:
            if parsed.get("companies") and not known:
                return []
            if doc_type == "annual_report" and fiscal_year is not None and known:
                covered = any(hw4.REGISTRY.report_years.get(k, set()) & {fiscal_year, fiscal_year + 1}
                              for k in known)
                if not covered:
                    return []

        if level >= 4:
            drop: set[str] = set()
            for key in known:
                drop.update(hw4.REGISTRY.company_tokens.get(key, ()))
                drop.update(key.split())
            if doc_type == "annual_report" and fiscal_year is not None:
                drop.update({str(fiscal_year), str(fiscal_year + 1)})
                drop.update(str(y) for y in range(2019, 2030))
            tokens = [t for t in hw4._query_tokens(question) if len(t) > 1 and t not in drop]
        else:
            tokens = _ws_tokens(question)
        scores = bm25.get_scores(tokens)

        def rank_within(indices: list[int], k: int, diverse: bool = False) -> list[int]:
            ranked = sorted(indices, key=lambda i: -scores[i])
            if not diverse:
                return ranked[:k]
            out, seen = [], set()
            for i in ranked:
                section = meta[i]["section"]
                if section and section in seen:
                    continue
                out.append(i)
                seen.add(section)
                if len(out) >= k:
                    return out
            return [i for i in ranked if i not in out][:k]

        pools = {k: company_pool(index, k, doc_type, fiscal_year) for k in known} if level >= 3 else {}
        search_space = [i for k in known for i in pools.get(k, [])] if level >= 3 and known else list(range(len(meta)))
        if level >= 3 and known and not search_space:
            search_space = list(range(len(meta)))  # before abstention exists: fall back to global

        picked: list[int] = []
        if level >= 5 and len(known) >= 2:  # per-company allocation for comparisons
            per = 2
            for key in known:
                pool = pools.get(key, [])
                top = rank_within(pool, per, diverse=True)
                if level >= 7 and len(top) >= 2:
                    first = top[0]
                    others = [i for i in pool if i != first and meta[i]["section"] != meta[first]["section"]]
                    table_others = [i for i in others if meta[i]["table"]]
                    second = rank_within(table_others or others, 1)
                    if second:
                        top = [first, second[0]]
                picked.extend(top)
            if len(picked) < hw4.MAX_RETRIEVED:
                taken = set(picked)
                leftovers = [i for k in known for i in pools.get(k, []) if i not in taken]
                picked.extend(rank_within(leftovers, hw4.MAX_RETRIEVED - len(picked)))
        else:
            picked = rank_within(search_space, hw4.MAX_RETRIEVED)

        picked = picked[: hw4.MAX_RETRIEVED]
        result = [chunks[i] for i in picked]
        if not result:
            return []
        if level >= 6 and len(known) == 1 and not hw4._is_answerable(question, result):
            return []
        return result

    return retrieve


# ---------------------------------------------------------------- the runner

def score_level(points_map: dict, rows: list[dict], ground_truth: dict, tables: list, docs_meta: dict,
                table_scores: list[float], docs_passed: float) -> dict:
    graded = [r for r in rows if r["id"] in ground_truth]
    answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
    unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
    parse_mean = sum(r["parse_score"] for r in graded) / max(len(graded), 1)
    non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
    recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
    kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
    rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
    accuracy = sum(r["correct"] for r in graded) / max(len(graded), 1)
    return {
        "tables": sum(table_scores) / max(len(table_scores), 1),
        "docs": docs_passed,
        "parse": parse_mean,
        "valid": non_empty,
        "recall": recall,
        "kept": kept,
        "rejected": rejected,
        "accuracy": accuracy,
        "points": (8 * (sum(table_scores) / max(len(table_scores), 1))
                   + 7 * docs_passed + 5 * non_empty + 10 * parse_mean
                   + 15 * min(1.0, max(0.0, (recall - 0.5) / 0.4))
                   + 10 * max(0.0, kept + rejected - 1) + 20 * accuracy),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HW4 ablation study")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--output", default="ablation.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    ground_truth = hw4.load_json(folder / "ground_truth.json") or {}
    docs_meta = hw4.load_json(folder / "docs.json") or {}
    tables = hw4.load_json(folder / "tables.json") or []

    # populate the corpus registry once (parse_query uses it from V3 on)
    for file_name, html in corpus.items():
        hw4.chunk_document(file_name, html)
    smart_chunks = [c for f in sorted(corpus) for c in hw4.chunk_document(f, corpus[f])
                    if len(c.page_content) <= hw4.MAX_CHUNK_CHARS]

    config = {  # level -> (chunk kind, tokeniser, k1)
        0: ("naive", _ws_tokens, None),
        1: ("naive_tables", _ws_tokens, None),
        2: ("smart", _ws_tokens, None),
        3: ("smart", _ws_tokens, None),
        4: ("smart", hw4._tokenize, 0.4),
        5: ("smart", hw4._tokenize, 0.4),
        6: ("smart", hw4._tokenize, 0.4),
        7: ("smart", hw4._tokenize, 0.4),
    }
    labels = {
        0: "B0 naive RAG (get_text, recursive splitter, global BM25, never [])",
        1: "V1 + table_to_text",
        2: "V2 + section chunking and contextual headers",
        3: "V3 + query parsing and metadata filtering",
        4: "V4 + tokenisation, synonyms, noise-token drop, k1=0.4",
        5: "V5 + per-company retrieval for comparisons",
        6: "V6 + abstention (rules + answerability check)",
        7: "V7 + comparison second-slot table chunk (final system)",
    }

    results = []
    for level in range(8):
        kind, tokeniser, k1 = config[level]
        if kind == "naive":
            chunks = [c for f in sorted(corpus) for c in naive_chunks(f, corpus[f], tables_to_text=False)
                      if len(c.page_content) <= hw4.MAX_CHUNK_CHARS]
        elif kind == "naive_tables":
            chunks = [c for f in sorted(corpus) for c in naive_chunks(f, corpus[f], tables_to_text=True)
                      if len(c.page_content) <= hw4.MAX_CHUNK_CHARS]
        else:
            chunks = smart_chunks

        if level >= 7:
            index = hw4.build_index(chunks)
        else:
            index = build_index_for(chunks, tokeniser, k1)

        table_scores = [hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables] if tables else []
        passed = 0.0
        if docs_meta:
            ok = 0
            for f, m in docs_meta.items():
                cs = naive_chunks(f, corpus[f], tables_to_text=True) if kind == "naive_tables" else \
                     (naive_chunks(f, corpus[f], False) if kind == "naive" else
                      [c for c in hw4.chunk_document(f, corpus[f])])
                ok += not hw4.document_problems(cs, None, m, f)
            passed = ok / len(docs_meta)

        retrieve = make_retrieve(level)
        parsed = {}
        retrieved = {}
        for qid, question in questions.items():
            parsed[qid] = hw4.parse_query(question) if level >= 3 else dict(NAIVE_PARSE)
            retrieved[qid] = retrieve(index, question)

        def answer(qid: str) -> tuple[str, str]:
            try:
                return qid, hw4.generate(questions[qid], retrieved[qid])
            except Exception as e:
                print(f"generate failed on {qid}: {e!r}")
                return qid, ""

        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(pool.map(answer, questions))

        rows = []
        for qid, question in questions.items():
            gold = ground_truth.get(qid)
            rows.append({
                "id": qid,
                "question": question,
                "parsed": parsed[qid],
                "parse_score": hw4.parse_score(parsed[qid], gold) if gold else 0.0,
                "retrieved": retrieved[qid],
                "valid": isinstance(retrieved[qid], list) and len(retrieved[qid]) <= hw4.MAX_RETRIEVED,
                "retrieval_hit": hw4.retrieval_hit(retrieved[qid], gold) if gold and gold["evidence"] else "",
                "answer": answers[qid],
                "correct": hw4.answer_correct(answers[qid], gold) if gold else False,
            })
        metrics = score_level({}, rows, ground_truth, tables, docs_meta, table_scores, passed)
        metrics["level"] = level
        metrics["label"] = labels[level]
        results.append(metrics)
        print(f"L{level}: tables {metrics['tables']:.0%} docs {metrics['docs']:.0%} parse {metrics['parse']:.0%} "
              f"valid {metrics['valid']:.0%} recall {metrics['recall']:.0%} kept {metrics['kept']:.0%} "
              f"rejected {metrics['rejected']:.0%} accuracy {metrics['accuracy']:.0%} -> {metrics['points']:.2f} pts")

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = __import__("csv").writer(f)
        writer.writerow(["level", "variant", "tables", "docs", "parse", "valid", "recall", "kept", "rejected",
                         "accuracy", "points"])
        for m in results:
            writer.writerow([m["level"], m["label"], f"{m['tables']:.3f}", f"{m['docs']:.3f}", f"{m['parse']:.3f}",
                             f"{m['valid']:.3f}", f"{m['recall']:.3f}", f"{m['kept']:.3f}", f"{m['rejected']:.3f}",
                             f"{m['accuracy']:.3f}", f"{m['points']:.2f}"])
    print(f"Wrote {args.output}")
    print(f"Usage: {hw4.USAGE.summary()}")


if __name__ == "__main__":
    main()
