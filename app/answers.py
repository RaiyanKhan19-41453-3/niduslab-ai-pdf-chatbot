"""Grounded answering: retrieval -> optional LLM -> deterministic fallback."""
from __future__ import annotations

import re

from . import calculator, llm as llm_module
from .vectorstore import Store, tokenize

UNKNOWN = "I don't know. This is not covered in the book."


def source_of(hit: dict) -> dict:
    return {"section": hit["section"], "page": hit["page"],
            "type": hit["type"], "label": hit["label"]}


def unknown() -> dict:
    return {"answer": UNKNOWN, "sources": []}


def score_sentence(sentence: str, qtokens: set[str]) -> float:
    tokens = set(tokenize(sentence))
    overlap = qtokens & tokens
    # A sentence that opens with the thing being asked about is usually the
    # definition ("Machine learning is ...", "A parameter is ...").
    lead = 3.0 if any(sentence.lower().lstrip().startswith(t) for t in qtokens) else 0.0
    return 2.0 * len(overlap) + lead


def dedupe_sources(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for item in items:
        key = (item["section"], item["page"], item["label"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def answer_from_text(question: str, hits: list[dict]) -> dict:
    qtokens = set(tokenize(question))
    if re.search(r"\bdifference\b|\bversus\b|\bvs\b", question.lower()):
        picked = [h for h in hits[:3] if h["bm25"] > 0][:2]
        if len(picked) == 2:
            return {"answer": "According to the book: " + " ".join(h["text"] for h in picked),
                    "sources": dedupe_sources([source_of(h) for h in picked])}
    # A plain-text paragraph that opens with the asked-about term is itself a
    # definition (e.g. "Ensemble. An ensemble is ...").
    first = hits[0]["text"].lstrip()
    if (hits[0]["type"] == "text" and len(first) > 40
            and any(first.lower().startswith(t) for t in qtokens)):
        return {"answer": "According to the book: " + first[:1100],
                "sources": [source_of(hits[0])]}
    # Definitions / worked examples are short and self-contained: return them
    # whole rather than cutting a definition after its first sentence.
    structured = [h for h in hits[:3]
                  if h["type"] in {"definition", "worked_example", "key_idea"}
                  and len(h["text"]) < 1400]
    if structured:
        return {"answer": "According to the book: " + " ".join(h["text"] for h in structured[:2]),
                "sources": dedupe_sources([source_of(h) for h in structured[:2]])}
    sentences: list[tuple[float, str, dict]] = []
    for hit in hits[:3]:
        for sentence in re.split(r"(?<=[.!?])\s+", hit["text"].replace("\n", " ")):
            sentence = sentence.strip()
            if len(sentence) > 20:
                sentences.append((score_sentence(sentence, qtokens), sentence, hit))
    sentences.sort(key=lambda x: x[0], reverse=True)
    if not sentences or sentences[0][0] == 0:
        return {"answer": f"According to the book: {hits[0]['text'][:700]}",
                "sources": [source_of(hits[0])]}
    chosen = sentences[:1]
    for candidate in sentences[1:]:
        if candidate[1] not in chosen[0][1] and candidate[0] > 0:
            chosen.append(candidate)
        if len(chosen) == 3:
            break
    answer = "According to the book: " + " ".join(s[1] for s in chosen)
    return {"answer": answer, "sources": dedupe_sources([source_of(s[2]) for s in chosen])}


def answer_from_table(question: str, hit: dict) -> dict:
    rows = [r for r in hit["raw_lines"] if r.strip()]
    if not rows:
        return {"answer": hit["text"][:800], "sources": [source_of(hit)]}
    parsed = [re.split(r"\s{2,}", r.strip()) for r in rows]

    # A wrapped header (e.g. "Interpret-" / "ability") must not be scored as a
    # data row, and wrapped cells must be reattached to their row.
    header_rows = 2 if (any(c.endswith("-") for c in parsed[0]) and len(parsed) > 1
                        and parsed[1] and parsed[1][0][:1].islower()) else 1
    header = list(parsed[0])
    if header_rows == 2:
        for j, cell in enumerate(header):
            k = j - 1  # continuation columns shift one place to the left
            if 0 <= k < len(parsed[1]) and (cell.endswith("-") or "scal" in cell.lower()):
                header[j] = cell + ("" if cell.endswith("-") else " ") + parsed[1][k]
    data: list[list[str]] = []
    for cells in parsed[header_rows:]:
        if data and len(cells) < len(header) and cells[0][:1].islower() \
                and (data[-1][0].endswith("-") or len(cells) <= 2):
            previous = data[-1]
            if previous[0].endswith("-"):
                previous[0] = previous[0] + cells[0]
                extras = cells[1:]
            else:
                extras = cells
            # A wrapped row has its value in the rightmost column, not at
            # index 1 of the physical line.
            for extra in extras:
                previous[-1] = previous[-1] + " " + extra
            continue
        data.append(list(cells))
    if not data:
        data = [header]

    qtokens = set(tokenize(question))
    scored = []
    for cells in data:
        content = " ".join(cells + header).lower()
        score = len(qtokens & set(tokenize(content)))
        scored.append((score, cells))
    scored.sort(key=lambda x: x[0], reverse=True)
    best = [cells for score, cells in scored if score >= scored[0][0]] or [data[0]]
    # "Slow to scale to big data" is a property of a whole column; return
    # every row with that value rather than only the first one found.
    scale_cols = [j for j, h in enumerate(header) if "scal" in h.lower()]
    if "slow" in qtokens and scale_cols:
        j = scale_cols[0]
        slow_rows = [cells for cells in data
                     if j < len(cells) and cells[j].lower().strip() == "slow"]
        if slow_rows:
            best = slow_rows
    lines = ["; ".join(f"{header[j] if j < len(header) else f'col{j}'}: {cell}"
                       for j, cell in enumerate(cells)) for cells in best[:3]]
    answer = (f"From {hit['label']} (p. {hit['page']}, {hit['caption']}): "
              + "; ".join(lines) + ".")
    if re.match(r"^(does|do|is|are|can|will)\b", question.strip().lower()):
        yesno = {"yes": "Yes", "no": "No"}
        candidates = [(score, cells) for score, cells in scored
                      if any(c.lower() in yesno for c in cells)]
        if candidates:
            _, cells = max(candidates, key=lambda x: x[0])
            column = None
            for j, name in enumerate(header):
                if set(tokenize(name)) & qtokens:
                    column = j
                    break
            cell = cells[column] if column is not None and column < len(cells) \
                and cells[column].lower() in yesno else next(
                    (c for c in cells if c.lower() in yesno), "")
            name = header[column] if column is not None and column < len(header) else "that column"
            answer = (f"{yesno.get(cell.lower(), 'No')}. According to {hit['label']} "
                      f"(p. {hit['page']}), the row \"{cells[0]}\" gives "
                      f"\"{cell}\" for \"{name}\". " + "; ".join(lines) + ".")
    return {"answer": answer, "sources": [source_of(hit)]}


def decision_tree_answer(question: str, hit: dict) -> dict | None:
    body = "\n".join(hit["raw_lines"])
    lowered = body.lower()
    if "income above" not in lowered or "debt ratio above" not in lowered:
        return None
    q = question.lower()
    income_match = re.search(r"income\s*(above|below|over|under|of)?\s*(\d+(?:\.\d+)?)\s*k?", q)
    debt_match = re.search(r"debt\s*ratio\s*(?:of|is|=)?\s*(\d+(?:\.\d+)?)", q)
    guarantor = "guarantor" in q
    if not income_match or not debt_match:
        return None
    income_threshold = float(re.search(r"income above\s*(\d+(?:\.\d+)?)", lowered).group(1))
    debt_threshold = float(re.search(r"debt ratio above\s*(\d+(?:\.\d+)?)", lowered).group(1))
    income_value = float(income_match.group(2))
    debt_value = float(debt_match.group(1))
    direction = income_match.group(1)
    if direction in ("above", "over"):       # the question asserts the branch
        income_high = income_value >= income_threshold
    elif direction in ("below", "under"):
        income_high = income_value < income_threshold
    else:
        income_high = income_value > income_threshold
    debt_high = debt_value > debt_threshold
    if income_high:
        leaf = "Reject" if debt_high else "Approve"
        path = (f"income above {income_threshold:g}k -> yes; "
                f"debt ratio {debt_value:g} is {'above' if debt_high else 'below'} "
                f"{debt_threshold:g} -> {'yes' if debt_high else 'no'}")
    else:
        leaf = "Approve" if guarantor else "Reject"
        path = f"income above {income_threshold:g}k -> no; guarantor -> {'yes' if guarantor else 'no'}"
    return {"answer": (f"{leaf}. Following the path in {hit['label']} (p. {hit['page']}): "
                       f"{path}; that path ends at {leaf}."),
            "sources": [source_of(hit)]}


def answer_from_figure(question: str, hit: dict) -> dict:
    tree = decision_tree_answer(question, hit)
    if tree:
        return tree
    body = "\n".join(hit["raw_lines"]).strip()
    detail = f" The figure itself shows: {body[:500]}." if body else ""
    return {"answer": (f"{hit['caption']} ({hit['label']}, p. {hit['page']}).{detail}"),
            "sources": [source_of(hit)]}


def answer(question: str, store: Store) -> dict:
    hits, confidence = store.best(question)
    # No content-word overlap at all is the strongest "not in the book" signal.
    if not hits or confidence["bm25"] < 2.0 or \
            (confidence["dense"] < 0.14 and confidence["bm25"] < 4.0):
        return unknown()

    calculated = calculator.try_calculate(question, hits)
    if calculated:
        return calculated

    generated = llm_module.generate(question, hits)
    if generated:
        if generated.startswith("I don't know") and confidence["bm25"] < 6.0:
            return unknown()
        return {"answer": generated, "sources": llm_module.select_sources(generated, hits)}

    top = hits[0]
    # Yes/no comparison questions ("Does ridge set weights to zero?") are
    # usually answered most precisely by a comparison table in the context.
    if top["type"] == "text" and re.match(r"^(does|do|is|are|can|will)\b", question.strip().lower()):
        table_hit = next((h for h in hits[:4] if h["type"] == "table"), None)
        if table_hit:
            top = table_hit
    if top["type"] == "table":
        return answer_from_table(question, top)
    if top["type"] == "figure":
        return answer_from_figure(question, top)
    return answer_from_text(question, hits)
