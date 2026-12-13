"""HTML report generator: coalition keys and injection safety (no LLM calls)."""
from html.parser import HTMLParser

import pytest

import shap_matrix_analysis as sma

XSS_RULE = "\"); alert(1); (\" '><script>alert('rule')</script><img src=x onerror=alert(2)>"
XSS_DOC = "x\"' onmouseover=\"alert(3)\" <script>alert('doc')</script></td><td onclick=\"alert(4)"
XSS_ID = "D\"' onfocus=\"alert(5)\" autofocus x=\""
XSS_STATUS = "PASSED</small><script>alert('status')</script>"


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []  # (tag, {attr: value})

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _parse(html):
    c = _Collector()
    c.feed(html)
    return c.tags


def _fake_llm(monkeypatch):
    def score(rule_text, status, ctx, pool, meta="", deadline=None):
        return 0.2 + 0.1 * ctx.count("[Document ID")

    monkeypatch.setattr(sma, "get_confidence_score", score)


def _docs(ids, content="plain content"):
    return [
        {"id": i, "type": "report", "content": content, "channel": "c", "created": ""}
        for i in ids
    ]


def _run(monkeypatch, docs, rule):
    _fake_llm(monkeypatch)
    result = sma.analyse_rule(rule, docs, None, "")
    return result, sma.build_html_table([result], docs, [rule])


@pytest.mark.parametrize("n_docs", [1, 2, 3])
def test_coalition_table_uses_real_masks(monkeypatch, n_docs):
    ids = [f"DOC{i}" for i in range(n_docs)]
    rule = {"id": "R1", "rule": "text", "status": "PASSED"}
    result, html = _run(monkeypatch, _docs(ids), rule)  # used to raise IndexError for 1 doc

    assert all(isinstance(k, tuple) and isinstance(k[1], tuple) for k in result["coalitions"])
    for key in result["coalitions"]:
        mask = "".join(str(x) for x in key[1])
        assert f"font-size: 0.85em;'>{mask}</td>" in html
    # garbled masks looked like "0(0, 1, 0)" / "(0, 1)"
    assert "(0, " not in html and ", 1)" not in html
    assert len(mask) == n_docs


def test_legacy_flat_mask_keys_still_render():
    docs = _docs(["A", "B"])
    result = {
        "rule_id": "R1", "rule_text": "t", "rule_status": "PASSED",
        "doc_ids": ["A", "B"], "shap_values": [0.1, -0.1],
        "coalitions": {(1, 0): {"llm_confidence": 0.9, "index": 0}},
    }
    html = sma.build_html_table([result], docs)
    assert "font-size: 0.85em;'>10</td>" in html


def test_untrusted_text_cannot_break_out_of_attributes(monkeypatch):
    docs = _docs([XSS_ID, "SAFE"], content=XSS_DOC)
    rule = {"id": 'R"1\'', "rule": XSS_RULE, "status": XSS_STATUS}
    result, html = _run(monkeypatch, docs, rule)

    tags = _parse(html)
    # No attacker-controlled attributes or elements were created.
    forbidden_attrs = {"onmouseover", "onerror", "onfocus", "autofocus", "x"}
    for tag, attrs in tags:
        assert not (forbidden_attrs & set(attrs)), (tag, attrs)
        if tag == "img":
            pytest.fail("injected <img> element")
    assert "alert('rule')" not in "".join(
        a for t, at in tags if t == "script" for a in at.values()
    )
    # No inline handler carries untrusted data: only static handlers remain.
    handlers = {
        attrs["onclick"] for tag, attrs in tags if "onclick" in attrs
    }
    assert all(h.startswith(("closeModal", "toggleAccordion('accordion_")) for h in handlers), handlers
    # The injected <script> markup is not present unescaped anywhere in the body.
    assert "<script>alert(" not in html
    assert "onmouseover=\"alert" not in html


def test_modal_payload_round_trips_exactly(monkeypatch):
    docs = _docs(["DOC-1", "DOC-2"], content=XSS_DOC)
    rule = {"id": "R1", "rule": XSS_RULE, "status": "PASSED"}
    _, html = _run(monkeypatch, docs, rule)

    modal = [a for t, a in _parse(html) if "data-modal-title" in a]
    by_title = {a["data-modal-title"]: a["data-modal-content"] for a in modal}
    # What the browser reads back via dataset equals the original text, verbatim.
    assert by_title["R1"] == XSS_RULE
    assert by_title["DOC-1"] == XSS_DOC
    assert by_title["DOC-2"] == XSS_DOC


def test_modal_handler_reads_dataset_not_inline_code():
    html = sma.build_html_table(
        [{"rule_id": "R", "rule_text": "t", "rule_status": "PASSED",
          "doc_ids": ["A"], "shap_values": [0.0], "coalitions": {}}],
        _docs(["A"]),
    )
    assert "dataset.modalTitle" in html and "dataset.modalContent" in html
    assert "textContent = content" in html  # modal renders as text, never HTML


def test_document_link_is_escaped(tmp_path):
    docs = _docs(["A'B\"C"])
    result = {
        "rule_id": "R", "rule_text": "t", "rule_status": "PASSED",
        "doc_ids": ["A'B\"C"], "shap_values": [0.3], "coalitions": {},
    }
    html = sma.build_html_table([result], docs, output_dir=tmp_path)
    for tag, attrs in _parse(html):
        if tag == "a" and attrs.get("href", "").startswith("documents/"):
            assert attrs["href"].endswith(".html") and '"' not in attrs["href"]


def test_shipped_sample_report_has_no_inline_modal_handlers():
    from pathlib import Path

    sample = Path(__file__).resolve().parent.parent / "docs/media/example-shap-matrix.html"
    html = sample.read_text(encoding="utf-8")
    tags = _parse(html)
    assert not any("openModal(" in a.get("onclick", "") for _, a in tags)
    assert sum("data-modal-title" in a for _, a in tags) > 0
    assert "dataset.modalContent" in html
