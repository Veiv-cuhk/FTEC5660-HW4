"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# My code (Tasks 1-3): parsing, chunking, query parsing, retrieval, abstention.
#
# Design in one paragraph:
#   - Task 1.1 tables: BeautifulSoup walk; every data row becomes one line
#     "row label | column header: value | ...", the caption (with the unit) is
#     repeated on top, section rows are kept as bare lines.
#   - Task 1.2 chunking: walk the document in order, one unit per paragraph /
#     list / table (tables via table_to_text), pack units into chunks of at
#     most 1,500 chars, split oversized units at sentence / line boundaries and
#     give every chunk a short contextual header with the metadata and section.
#     The metadata (company, fiscal year, doc type) is parsed from the first
#     lines of the HTML (cover, broker line, headings).
#   - Task 2.2 query parsing: deterministic. Companies come from the corpus
#     registry filled while chunking (corpus companies, brokers, auditors are
#     all known), plus a "similar name" rule that keeps blended names such as
#     "Northgate Robotic Systems" so they can be rejected later. Years come
#     from FY\d{4} first, then bare 19xx/20xx. Doc type from keyword rules.
#   - Task 2 retrieval: BM25 (rank_bm25) over letter+digit tokens with a light
#     plural stemmer, scored only inside a metadata-filtered subset: for each
#     company in the question, its own chunks; the fiscal-year filter prefers
#     the report of the year asked and falls back to next year's report (which
#     repeats the prior-year column); earnings calls and research reports are
#     their own doc type. Comparisons retrieve per company (2+2 chunks).
#   - Task 3 abstention: return [] if no queried company is in the corpus, or
#     if the asked year is not covered by any report of that company, or when
#     an answerability check (one LLM call, allowed here) says the retrieved
#     chunks do not state the specific fact asked.
# =============================================================================

from bs4 import BeautifulSoup, Comment
from rank_bm25 import BM25Okapi

_WORD_RE = re.compile(r"[A-Za-z]+|\d+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_YEAR_FY_RE = re.compile(r"\bFY\s?(\d{4})\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

# small, deliberate stop-word list: function words only, the content words of
# finance questions (cash, revenue, employees, ...) are kept.
STOPWORDS = {
    "a", "an", "the", "of", "in", "at", "on", "for", "to", "and", "or", "as", "by", "was", "were",
    "is", "are", "did", "does", "do", "what", "which", "who", "whom", "how", "much", "many", "more",
    "had", "have", "has", "its", "it", "their", "they", "them", "his", "her", "than", "between",
    "that", "this", "from", "with", "about", "report", "reports",
}

# query expansion: a handful of near-synonyms that BM25 cannot infer. Keys are
# already stemmer-normalised (see _tokenize).
SYNONYMS = {
    "employee": {"staff", "workforce", "headcount", "people"},
    "revenue": {"sale", "turnover"},
    "borrowing": {"debt", "loan"},
    "inventory": {"stock"},
    "headquartered": {"headquarter", "based", "located", "city"},
    "city": {"headquarter", "headquarters", "based"},
    "auditor": {"audit"},
    "repurchase": {"buyback"},
    "guidance": {"guide", "outlook", "expect"},
    "cash": {"cash"},
    "profit": {"income"},
    "rating": {"recommend", "recommendation", "grade"},
    "segment": {"division", "business"},
    "region": {"geography", "market"},
}

def _clean(text: Any) -> str:
    """Collapse all whitespace runs."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _soup_of(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "head"]):
        tag.decompose()
    return soup


def _tokenize(text: str) -> list[str]:
    """Lower-case letter/number tokens; strip one trailing 's' (plural) but keep 'ss'."""
    out = []
    for raw in _WORD_RE.findall(str(text).lower()):
        if raw in STOPWORDS:
            continue
        if len(raw) > 3 and raw.endswith("s") and not raw.endswith("ss"):
            raw = raw[:-1]
        out.append(raw)
    return out


def _query_tokens(question: str) -> list[str]:
    tokens = _tokenize(question)
    extra = []
    for token in tokens:
        extra.extend(SYNONYMS.get(token, ()))
    return tokens + extra


# -----------------------------------------------------------------------------
# The corpus registry, filled while chunk_document runs (it is called for every
# document before parse_query / build_index / retrieve see a question).
# -----------------------------------------------------------------------------

class _CorpusRegistry:
    def __init__(self) -> None:
        self.companies: dict[str, str] = {}          # company_key -> display name
        self.company_tokens: dict[str, set[str]] = {}  # company_key -> distinctive tokens
        self.brokers: set[str] = set()
        self.auditors: set[str] = set()
        self.report_years: dict[str, set[int]] = {}

    def reset(self) -> None:
        self.__init__()


REGISTRY = _CorpusRegistry()


def _register_company(name: str, doc_type: str, fiscal_year: int | None) -> str:
    key = company_key(name)
    if not key:
        return ""
    REGISTRY.companies.setdefault(key, _clean(name))
    tokens = {t for t in key.split() if len(t) >= 4}
    REGISTRY.company_tokens.setdefault(key, tokens)
    if doc_type == "annual_report" and fiscal_year:
        REGISTRY.report_years.setdefault(key, set()).add(fiscal_year)
    return key


# -----------------------------------------------------------------------------
# Task 1.1: HTML tables -> text.
# -----------------------------------------------------------------------------

def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = _soup_of(table_html)
    table = soup.find("table") or soup
    lines: list[str] = []

    caption = table.find("caption")
    if caption is not None:
        cap = _clean(caption.get_text(" ", strip=True))
        if cap:
            lines.append(cap)

    head_rows = table.select("thead tr")
    headers: list[str] = []
    if head_rows:
        headers = [_clean(c.get_text(" ", strip=True)) for c in head_rows[-1].find_all(["th", "td"])]

    body_rows = table.select("tbody tr") or table.find_all("tr")
    for row in body_rows:
        cells = row.find_all(["th", "td"])
        if not cells:
            continue
        texts = [_clean(c.get_text(" ", strip=True)) for c in cells]
        # a section header row (e.g. "Assets") carries no data values
        if all(c.name == "th" for c in cells) and not any(texts[1:]):
            if texts[0]:
                lines.append(texts[0])
            continue
        label, values = texts[0], texts[1:]
        columns = headers[1:1 + len(values)] or [f"col{i + 1}" for i in range(len(values))]
        parts = []
        for column, value in zip(columns, values):
            if not value:
                continue
            parts.append(f"{column}: {value}" if column else value)
        if label and parts:
            lines.append(f"{label} | " + " | ".join(parts))
        elif label:
            lines.append(label)
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Task 1.2: chunking with metadata.
# -----------------------------------------------------------------------------

# a small header (metadata + section) is prefixed to every chunk, so the usable
# body budget stays below MAX_CHUNK_CHARS (defined in the provided code below).
def _chunk_budget() -> int:
    return MAX_CHUNK_CHARS - 140


def _doc_meta(soup: BeautifulSoup) -> dict:
    """company / fiscal_year / doc_type (+ broker) from the first lines of the document."""
    body = soup.body or soup
    h1 = _clean(body.h1.get_text(" ", strip=True)) if body.h1 else ""
    company = _clean(re.sub(r"\([^)]*\)", "", h1))
    title = _clean(soup.title.get_text(" ", strip=True)) if soup.title else ""
    headings = [_clean(h.get_text(" ", strip=True)) for h in body.find_all(["h1", "h2", "h3"])]
    first_lines = " \n ".join([title, h1, *headings]).lower()

    broker = ""
    broker_div = body.find(class_=re.compile("broker", re.I))
    if broker_div is not None:
        broker = _clean(broker_div.get_text(" ", strip=True)).split("|")[0].strip()

    if broker_div is not None or "equity research" in first_lines:
        doc_type = "research_report"
        match = re.search(r"FY\s?(\d{4})", first_lines)
        fiscal_year = int(match.group(1)) if match else 2025
    elif "earnings conference call" in first_lines or "earnings call" in first_lines:
        doc_type = "earnings_call"
        match = re.search(r"full year (\d{4})", first_lines) or re.search(r"\b(20\d{2})\b", first_lines)
        fiscal_year = int(match.group(1)) if match else 2025
    else:
        doc_type = "annual_report"
        body_text = _clean(body.get_text(" ", strip=True))
        match = (re.search(r"fiscal year ended 31 december (\d{4})", body_text.lower())
                 or re.search(r"annual report (\d{4})", (title + " " + _clean(body.get_text(" ", strip=True)[:2000])).lower())
                 or re.search(r"\b(20\d{2})\b", title))
        fiscal_year = int(match.group(1)) if match else 2024
    return {"company": company, "fiscal_year": fiscal_year, "doc_type": doc_type, "broker": broker}


def _extract_auditor(body: BeautifulSoup) -> str:
    """The independent auditor, named right after an 'auditor' heading."""
    for heading in body.find_all(["h2", "h3", "h4"]):
        if "auditor" not in heading.get_text(strip=True).lower():
            continue
        for sibling in heading.find_next_siblings():
            text = _clean(sibling.get_text(" ", strip=True))
            match = re.match(r"([A-Z][A-Za-z&. ']+?(?:LLP|LLC|Ltd|Limited|Inc|PLC|plc|PwC|KPMG|EY))\b", text)
            if match:
                return match.group(1).strip()
            break
    return ""


def _walk_blocks(element: Any, section: str, out: list[tuple[str, str, bool]]) -> None:
    """Collect (section, text, is_table) units in document order; tables stay whole."""
    for child in element.children:
        if isinstance(child, Comment):
            continue
        if not getattr(child, "name", None):
            continue
        name = child.name
        if name in ("h1", "h2", "h3", "h4"):
            section = _clean(child.get_text(" ", strip=True))
            out.append((section, f"# {section}", False))
        elif name in ("div", "section", "article", "header", "footer", "main"):
            _walk_blocks(child, section or _clean(child.get_text(" ", strip=True))[:60], out)
        elif name == "table":
            out.append((section, table_to_text(str(child)), True))
        elif name in ("p", "ul", "ol", "blockquote", "dl"):
            text = child.get_text("\n" if name in ("ul", "ol", "dl") else " ", strip=True)
            text = _clean(text.replace("\n", " \u2022 "))
            if text:
                out.append((section, text, False))


def _split_long_unit(text: str, budget: int) -> list[str]:
    """Split an oversized unit into pieces of at most *budget* characters."""
    if len(text) <= budget:
        return [text]
    if "\n" in text:  # table text: split on lines
        pieces, current = [], ""
        for line in text.splitlines():
            candidate = f"{current}\n{line}" if current else line
            if len(candidate) <= budget or not current:
                current = candidate
            else:
                pieces.append(current)
                current = line
        if current:
            pieces.append(current)
        if len(pieces) > 1 and len(text.splitlines()[0]) + 40 < budget:
            first_line = text.splitlines()[0]
            pieces = [p if p.startswith(first_line) or i == 0 else f"{first_line}\n{p}"
                      for i, p in enumerate(pieces)]
        return pieces
    pieces, current = [], ""
    for sentence in SENTENCE_SPLIT_RE.split(text):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= budget or not current:
            current = candidate
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = _soup_of(html)
    meta = _doc_meta(soup)
    body = soup.body or soup
    company, doc_type, fiscal_year = meta["company"], meta["doc_type"], int(meta["fiscal_year"])
    broker, auditor = meta["broker"], (_extract_auditor(body) if doc_type == "annual_report" else "")

    key = _register_company(company, doc_type, fiscal_year)
    if broker:
        REGISTRY.brokers.add(company_key(broker))
    if auditor:
        REGISTRY.auditors.add(company_key(auditor))

    blocks: list[tuple[str, str, bool]] = []
    _walk_blocks(body, "", blocks)

    doc_label = {"annual_report": "Annual report", "earnings_call": "Earnings call",
                 "research_report": "Research report"}[doc_type]

    # pack units into chunks; a chunk never mixes sections, so the header is exact
    packed: list[tuple[str, list[str], bool]] = []
    current: list[str] = []
    current_section = ""
    current_table = False
    budget = _chunk_budget()  # room for the contextual header
    for section, text, is_table in blocks:
        pieces = _split_long_unit(text, budget)
        for piece in pieces:
            if current and (section != current_section or len("\n".join(current)) + len(piece) + 1 > budget):
                packed.append((current_section, current, current_table))
                current = []
            current_section = section
            current_table = is_table
            current.append(piece)
    if current:
        packed.append((current_section, current, current_table))

    chunks: list[Document] = []
    for section, part, is_table in packed:
        content = "\n".join(part).strip()
        if not content:
            continue
        header_bits = [company, f"{doc_label} FY{fiscal_year}"]
        if section:
            header_bits.append(section[:60])
        header = "[" + " | ".join(header_bits) + "]"
        body_text = content
        if len(header) + 1 + len(body_text) > MAX_CHUNK_CHARS:
            body_text = body_text[: MAX_CHUNK_CHARS - len(header) - 1]
        page = f"{header}\n{body_text}"
        chunks.append(Document(page_content=page, metadata={
            "source": file_name,
            "company": company,
            "fiscal_year": fiscal_year,
            "doc_type": doc_type,
            "section": section,
            "table": is_table,
        }))
    return chunks


# -----------------------------------------------------------------------------
# Task 2.2: query parsing.
# -----------------------------------------------------------------------------

def _capitalized_spans(question: str) -> list[str]:
    """Maximal runs of capitalised words (allowing small connectors), as candidate names."""
    tokens = re.findall(r"[A-Za-z&.]+|\d+|[^A-Za-z\d\s]", question)
    spans, current = [], []
    connectors = {"of", "the", "and", "for", "de", "van", "der"}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if re.match(r"^[A-Z]", token) and re.match(r"^[A-Za-z&.]+$", token):
            group = [token]
            j = i + 1
            while j < len(tokens):
                nxt = tokens[j]
                if re.match(r"^[A-Z][A-Za-z&.]*$", nxt):
                    group.append(nxt)
                    j += 1
                elif nxt.lower() in connectors and j + 1 < len(tokens) and re.match(r"^[A-Z]", tokens[j + 1]):
                    group.extend([nxt, tokens[j + 1]])
                    j += 2
                else:
                    break
            spans.append(" ".join(group))
            i = j
        else:
            i += 1
    return spans


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    question = str(question)
    qkey = " " + company_key(question) + " "

    # --- companies -----------------------------------------------------------
    found: list[str] = []
    seen_keys: set[str] = set()
    for key, display in REGISTRY.companies.items():
        if key and f" {key} " in qkey:
            found.append(display)
            seen_keys.add(key)

    excluded_keys = seen_keys | REGISTRY.brokers | REGISTRY.auditors
    first_tokens = {key.split()[0] for key in REGISTRY.companies if key.split()}
    all_company_tokens = set().union(*REGISTRY.company_tokens.values()) if REGISTRY.company_tokens else set()

    for span in _capitalized_spans(question):
        key = company_key(span)
        if not key or key in excluded_keys or f" {key} " not in qkey:
            continue
        if key in seen_keys:
            continue
        tokens = set(key.split())
        # a company that is not in the corpus keeps the name of a corpus company
        # (e.g. "Northgate Robotic Systems"): it shares the distinctive first
        # token, or several tokens, with a corpus company. Words that merely
        # appear inside company names (segments, regions, titles) are ignored.
        shares_first = bool(tokens & first_tokens)
        multi = sum(1 for t in tokens if t in all_company_tokens) >= 2
        if shares_first or multi:
            found.append(span)
            seen_keys.add(key)

    # --- fiscal year ---------------------------------------------------------
    fy_match = _YEAR_FY_RE.findall(question)
    if fy_match:
        fiscal_year = int(fy_match[-1])
    else:
        years = _YEAR_RE.findall(question)
        fiscal_year = int(years[-1]) if years else None

    # --- doc type ------------------------------------------------------------
    low = question.lower()
    if re.search(r"credit rating", low):
        doc_type = "annual_report"
    elif re.search(r"target price|results review|investment rating|\brating\b|equity research|broker"
                   r"|analyst|forecast|estimate", low):
        doc_type = "research_report"
    elif re.search(r"earnings call|conference call|webcast|guidance|guided|\bguide\b|share repurchase"
                   r"|repurchase programme", low):
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"

    return {"companies": found, "fiscal_year": fiscal_year, "doc_type": doc_type}


# -----------------------------------------------------------------------------
# Tasks 2 and 3: index, retrieval, abstention.
# -----------------------------------------------------------------------------

def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    token_lists = [_tokenize(c.page_content) for c in chunks]
    # k1 below the default 1.5 keeps a chunk that repeats the keyword ten times
    # (a cash flow statement full of "cash") from outranking the one chunk that
    # states the fact once, in a table row.
    bm25 = BM25Okapi(token_lists, k1=0.4) if token_lists else None
    meta = []
    for c in chunks:
        m = c.metadata or {}
        meta.append({
            "key": company_key(m.get("company", "")),
            "doc_type": m.get("doc_type", ""),
            "fiscal_year": as_year(m.get("fiscal_year")),
            "source": m.get("source", ""),
            "section": squash(m.get("section", "")),
            "table": bool(m.get("table")),
        })
    return {"bm25": bm25, "chunks": list(chunks), "meta": meta}

_ANSWERABILITY_PROMPT = """You check whether a library of company reports can answer one question.

Context (passages retrieved from the library):
{context}

Question: {question}

Decide:
- YES if at least one passage explicitly states the specific fact the question asks for - the same
  figure (for the same company and the same period the question names) or the same name.
- NO if the passages are only about a similar topic, a different company, a different year, or the
  fact simply does not appear. Do not infer or compute anything.

Reply with exactly one word, YES or NO."""


_answerability_llm: Any = None


def _context_snippet(chunks: list[Document], limit: int = 7000) -> str:
    parts = []
    used = 0
    for i, chunk in enumerate(chunks, 1):
        text = chunk.page_content[:1200]
        if used + len(text) > limit:
            break
        used += len(text)
        meta = chunk.metadata or {}
        header = " | ".join(f"{k}: {meta.get(k)}" for k in ("source", "company", "fiscal_year", "doc_type")
                            if meta.get(k) not in (None, ""))
        parts.append(f"[{i}] {header}\n{text}")
    return "\n\n".join(parts)


def _is_answerable(question: str, chunks: list[Document]) -> bool:
    """One LLM call (allowed in retrieve): does the retrieved context state the fact asked?"""
    global _answerability_llm
    if _answerability_llm is None:
        _answerability_llm = make_llm(temperature=0.0, max_tokens=8)
    prompt = _ANSWERABILITY_PROMPT.format(context=_context_snippet(chunks), question=question)
    try:
        reply = str(_answerability_llm.invoke(prompt).content).strip().upper()
    except Exception:
        return True  # fail open: a failed check must not silently reject answerable questions
    return reply.startswith("YES")


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    parsed = parse_query(question)
    companies = [c for c in (parsed.get("companies") or []) if _clean(c)]
    fiscal_year = parsed.get("fiscal_year")
    doc_type = parsed.get("doc_type") or "annual_report"

    known_keys = []
    for name in companies:
        key = company_key(name)
        if key in REGISTRY.companies:
            known_keys.append(key)
    if companies and not known_keys:
        return []  # none of the queried companies is in the corpus

    bm25: BM25Okapi | None = index["bm25"]
    if bm25 is None:
        return []
    # the metadata filter already pins the company and the year, so the BM25
    # query drops those tokens (and single-character junk from possessives):
    # they are in every candidate chunk's header and only add noise.
    drop_tokens: set[str] = set()
    for key in known_keys:
        drop_tokens.update(REGISTRY.company_tokens.get(key, ()))
        drop_tokens.update(key.split())
    if doc_type == "annual_report":
        # the year filter has already picked the report; the year token would
        # otherwise boost prose that merely mentions both years.
        if fiscal_year is not None:
            drop_tokens.update({str(fiscal_year), str(fiscal_year + 1)})
        drop_tokens.update(str(y) for y in range(2019, 2030))
    query_tokens = [t for t in _query_tokens(question)
                    if len(t) > 1 and t not in drop_tokens]
    scores = bm25.get_scores(query_tokens)
    meta = index["meta"]
    chunks = index["chunks"]

    def rank_within(indices: list[int], k: int, diverse: bool = False) -> list[int]:
        ranked = sorted(indices, key=lambda i: -scores[i])
        if not diverse:
            return ranked[:k]
        picked_i, seen_sections = [], set()
        for i in ranked:
            section = meta[i]["section"]
            if section and section in seen_sections and len(picked_i) < k:
                continue
            picked_i.append(i)
            seen_sections.add(section)
            if len(picked_i) >= k:
                break
        if len(picked_i) < k:  # not enough distinct sections: allow repeats
            for i in ranked:
                if i not in picked_i:
                    picked_i.append(i)
                    if len(picked_i) >= k:
                        break
        return picked_i[:k]

    def company_pool(key: str) -> list[int]:
        pool = [i for i, m in enumerate(meta) if m["key"] == key]
        if not pool:
            return []
        if doc_type in ("earnings_call", "research_report"):
            pool = [i for i in pool if meta[i]["doc_type"] == doc_type]
        else:
            pool = [i for i in pool if meta[i]["doc_type"] == "annual_report"]
            if fiscal_year is not None:
                years = REGISTRY.report_years.get(key, set())
                wanted = {fiscal_year} & years or {fiscal_year + 1} & years
                if not wanted:
                    return []
                pool = [i for i in pool if meta[i]["fiscal_year"] in wanted]
        return pool

    picked: list[int] = []
    if len(known_keys) >= 2:  # a comparison: give each company its own slots
        per = 2
        best: list[tuple[float, int]] = []
        pools: dict[str, list[int]] = {}
        for key in known_keys:
            pool = company_pool(key)
            pools[key] = pool
            top = rank_within(pool, per, diverse=True)
            if len(top) >= 2 and top[0] is not None:
                # the second slot goes to the best *table* chunk of another
                # section: the statements state the compared figure once, as
                # "Row | 31 December 2024: value", instead of the many related
                # numbers a cash flow statement carries (which invite the
                # generator to compare the wrong rows).
                first = top[0]
                others = [i for i in pool if i != first and meta[i]["section"] != meta[first]["section"]]
                table_others = [i for i in others if meta[i]["table"]]
                second = rank_within(table_others or others, 1)
                if second:
                    top = [first, second[0]] + [i for i in top[1:] if i != second[0]][1:]
            picked.extend(top)
            if pool:
                best.append((max(scores[i] for i in pool), key))
        remaining = MAX_RETRIEVED - len(picked)
        if remaining > 0:
            leftovers: list[int] = []
            for key in known_keys:
                taken = set(picked)
                leftovers.extend(i for i in pools[key] if i not in taken)
            picked.extend(rank_within(leftovers, remaining))
    elif known_keys:
        picked = rank_within(company_pool(known_keys[0]), MAX_RETRIEVED)
        if len(picked) < MAX_RETRIEVED:
            # top up from the company's other documents (calls/reports repeat key figures)
            pool = [i for i, m in enumerate(meta) if m["key"] == known_keys[0] and i not in set(picked)]
            picked.extend(rank_within(pool, MAX_RETRIEVED - len(picked)))
    else:
        # no company named: search everything
        picked = rank_within(list(range(len(meta))), MAX_RETRIEVED)

    picked = picked[:MAX_RETRIEVED]
    result = [chunks[i] for i in picked]
    if not result:
        return []

    # Task 3: abstention. The deterministic checks above already rejected unknown companies and
    # uncovered years; this LLM check (allowed here) catches figures the corpus does not disclose,
    # e.g. lobbying expenses. Comparisons of two corpus companies are always answerable.
    if len(known_keys) == 1 and not _is_answerable(question, result):
        return []
    return result


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
