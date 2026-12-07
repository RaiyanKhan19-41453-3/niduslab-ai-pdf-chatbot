"""Map internal block types to the API's required source vocabulary.

The contract allows only `text`, `table`, `figure` or `formula`, and `label`
must be a table/figure number or empty. Internal types such as `definition`
and `worked_example` are search labels, not API values.
"""
from __future__ import annotations

ALLOWED = {"text", "table", "figure", "formula"}


def public_source(hit: dict) -> dict:
    kind = hit.get("type", "text")
    kind = kind if kind in ALLOWED else "text"
    label = hit.get("label", "") if kind in {"table", "figure"} else ""
    return {
        "section": hit.get("section", ""),
        "page": int(hit["page"]),
        "type": kind,
        "label": label,
    }
