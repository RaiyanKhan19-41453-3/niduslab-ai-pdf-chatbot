# Demo video outline (3–5 minutes)

Keep it in one take if possible. Show the terminal and the JSON responses.

**0:00–0:45 — Build and start**
```bash
docker compose up --build -d
curl -s localhost:8000/health
```
Say: "Everything runs in Docker; there is no local install and no API key.
The image builds the index from the 48-page PDF during the build."

**0:45–1:30 — Architecture**
Point at `ARCHITECTURE.md`. Explain in one sentence each: layout extraction →
atomic chunks → FAISS + BM25 → grounded answer. Mention that tables keep their
columns, figures keep their drawn text, and arithmetic is done in Python.

**1:30–2:30 — Table question**
```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Which algorithms are slow to scale to big data?"}'
```
Show that both k-nearest neighbours and kernel SVM are returned with
`Table A.1.1`, p. 47. Then show the false-premise one:
`{"question":"Does ridge regression set weights to exactly zero?"}` → "No",
with the lasso cell from p. 18.

**2:30–3:30 — Figure question**
```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```
Point out that the tree is text drawn inside the PDF: the answer follows
income → yes, debt 0.5 > 0.45 → yes, leaf = Reject, cited as
`Figure 7.1.1`, p. 33.

**3:30–4:20 — Calculation**
```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"House-price model: 70 m², 5 years old. Price?"}'
```
Show `40 + 2.1 × 70 − 1.5 × 5 = 179.5` thousand dollars and the p. 16 source.
Say the arithmetic is Python, not the LLM.

**4:20–4:50 — Honesty / limits**
Ask `{"question":"What is the capital of France?"}` → "I don't know" with an
empty sources list. Then mention one limitation from `TEST_REPORT.md`: figures
whose meaning is only in the drawing are searchable only through the caption.

**4:50–5:00 — Close**
`docker compose --profile tools run --rm tests` → 27/27. Mention the repo link
and that the AI usage note is in `AI_USAGE.md`.
