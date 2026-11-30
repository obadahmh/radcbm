from __future__ import annotations

from concept_extraction.concepts.input import filter_report_sections


def test_filter_report_sections_keeps_requested_sections() -> None:
    text = (
        "HISTORY: clinical history here\n"
        "FINDINGS: line a\n"
        "line b\n"
        "IMPRESSION: line c\n"
    )
    out = filter_report_sections(text, ["FINDINGS", "IMPRESSION"], strict=True)
    assert "line a" in out
    assert "line c" in out
    assert "HISTORY" not in out.upper()


def test_filter_report_sections_compound_header_is_not_duplicated() -> None:
    text = "FINDINGS AND IMPRESSION: No pleural effusion.\nStable.\n"
    out = filter_report_sections(text, ["FINDINGS", "IMPRESSION"], strict=True)
    assert out.count("No pleural effusion.") == 1
    assert "Stable." in out


def test_filter_report_sections_handles_slash_headers() -> None:
    text = "IMPRESSION/CONCLUSION: No acute disease.\n"
    out = filter_report_sections(text, ["IMPRESSION"], strict=True)
    assert "No acute disease." in out


def test_filter_report_sections_strict_behavior() -> None:
    text = "No section headers here.\nJust text.\n"
    assert filter_report_sections(text, ["FINDINGS"], strict=True) == ""
    assert filter_report_sections(text, ["FINDINGS"], strict=False) == text

