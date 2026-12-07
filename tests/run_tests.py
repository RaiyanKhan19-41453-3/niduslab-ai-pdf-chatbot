"""Run the 26 question suite against the in-process FastAPI app."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from fastapi.testclient import TestClient

from app import config
from app.main import app

QUESTIONS = Path(__file__).with_name("test_questions.json")


def source_ok(expected: list[dict], actual: list[dict]) -> bool:
    for e in expected:
        if not any(s["page"] == e["page"] and (not e["label"] or s["label"] == e["label"])
                   for s in actual):
            return False
    return True


def main() -> None:
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    per_cat = defaultdict(lambda: [0, 0])
    failures = []
    with TestClient(app) as client:
        expected_provider = client.get("/health").json()["provider"]
        for case in cases:
            response = client.post("/ask", json={"question": case["question"]})
            if response.status_code != 200:
                failures.append({**case, "error": response.text[:200], "got": ""})
                per_cat[case["category"]][1] += 1
                continue
            got = response.json()
            answer = got.get("answer", "")
            # Book text is hard-wrapped; collapse whitespace before matching.
            low = " ".join(answer.lower().split())
            keywords = [" ".join(k.lower().split()) for k in case["keywords"]]
            if case.get("match") == "any":
                keyword_ok = any(k in low for k in keywords)
            else:
                keyword_ok = all(k in low for k in keywords)
            ok = keyword_ok and source_ok(case["sources"], got.get("sources", []))
            per_cat[case["category"]][0] += int(ok)
            per_cat[case["category"]][1] += 1
            if not ok:
                failures.append({**case, "got": answer, "got_sources": got.get("sources", [])})

    print(f"LLM provider during test: {expected_provider}")
    total_ok = sum(v[0] for v in per_cat.values())
    print(f"TOTAL: {total_ok}/{len(cases)}")
    for category, (ok, total) in per_cat.items():
        print(f"  {category:14s} {ok}/{total}")
    print("\nFAILURES")
    for f in failures:
        print(f" - [{f['category']}] {f['question']}")
        print(f"   expected: {f['keywords']} @ {f['sources']}")
        print(f"   got: {f.get('got', '')[:280]} | {f.get('got_sources', f.get('error', ''))}")

    out = config.INDEX_DIR / "test_results.json"
    out.write_text(json.dumps({"provider": expected_provider,
                               "per_category": dict(per_cat),
                               "total": f"{total_ok}/{len(cases)}",
                               "failures": failures}, indent=2, ensure_ascii=False))
    print(f"\nSaved detail to {out}")


if __name__ == "__main__":
    main()
