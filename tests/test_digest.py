"""Unit tests for digest.py — covers all pure utility and parsing functions."""
from __future__ import annotations

import base64
import threading

import httplib2
import pytest
from googleapiclient.errors import HttpError

import digest

from digest import (
    ArticleSummaryPayload,
    EmailItem,
    GmailLabel,
    KeyNumberPayload,
    KeyNumbersPayload,
    ScoredSummary,
    _build_daily_brief_markdown,
    _email_to_markdown_section,
    _expand_label_family,
    _extract_display_name,
    _fetch_email_items,
    _fetch_email_metadata,
    _fetch_items_for_summarisation,
    _generate_key_numbers_markdown,
    _gmail_open_url,
    _matches_filter,
    _normalize_date,
    _normalize_tags,
    _parse_csv_env,
    _parse_structured_response,
    _render_key_numbers,
    _scored_summary_from_payload,
    _summarise,
    _summarise_items,
    _truncate,
)


# ── _truncate ──────────────────────────────────────────────────────────────────

def test_truncate_short_string_unchanged():
    assert _truncate("hi", 10) == "hi"


def test_truncate_exact_length_unchanged():
    assert _truncate("hello", 5) == "hello"


def test_truncate_long_string_ends_with_ellipsis():
    result = _truncate("hello world", 7)
    assert result.endswith("…")
    assert len(result) <= 7


def test_truncate_empty_string():
    assert _truncate("", 10) == ""


def test_truncate_none_treated_as_empty():
    assert _truncate(None, 10) == ""  # type: ignore[arg-type]


def test_truncate_strips_whitespace():
    assert _truncate("  hi  ", 10) == "hi"


# ── _parse_csv_env ─────────────────────────────────────────────────────────────

def test_parse_csv_env_basic():
    assert _parse_csv_env("a, b, c") == ["a", "b", "c"]


def test_parse_csv_env_skips_empty_entries():
    assert _parse_csv_env("a,,b") == ["a", "b"]


def test_parse_csv_env_empty_string():
    assert _parse_csv_env("") == []


def test_parse_csv_env_single_value():
    assert _parse_csv_env("only") == ["only"]


def test_parse_csv_env_trims_whitespace():
    assert _parse_csv_env("  x , y  ") == ["x", "y"]


# ── _matches_filter ────────────────────────────────────────────────────────────

def test_matches_filter_no_keywords_always_false():
    assert _matches_filter("subject", "body", []) is False


def test_matches_filter_match_in_subject():
    assert _matches_filter("Buy Now!", "details", ["buy now"]) is True


def test_matches_filter_match_in_snippet():
    assert _matches_filter("Hello", "Click here to unsubscribe", ["unsubscribe"]) is True


def test_matches_filter_case_insensitive():
    assert _matches_filter("NEWSLETTER", "content", ["newsletter"]) is True


def test_matches_filter_no_match():
    assert _matches_filter("Interesting research", "good content", ["buy", "sale"]) is False


def test_matches_filter_partial_word_matches():
    assert _matches_filter("Wholesale pricing", "n/a", ["sale"]) is True


# ── _expand_label_family ───────────────────────────────────────────────────────

def _labels(*names: str) -> list[GmailLabel]:
    return [GmailLabel(id=f"id_{i}", name=n) for i, n in enumerate(names)]


def test_expand_label_family_includes_parent_and_children():
    labs = _labels("Inbox", "Work", "Work/Projects", "Work/Projects/2024")
    result = _expand_label_family(labs, "Work")
    assert [l.name for l in result] == ["Work", "Work/Projects", "Work/Projects/2024"]


def test_expand_label_family_no_match_returns_empty():
    labs = _labels("Inbox", "Personal")
    assert _expand_label_family(labs, "Work") == []


def test_expand_label_family_case_insensitive_lookup():
    labs = _labels("AI Product Management", "AI Product Management/News")
    result = _expand_label_family(labs, "ai product management")
    assert len(result) == 2


def test_expand_label_family_empty_name_returns_empty():
    labs = _labels("Inbox")
    assert _expand_label_family(labs, "") == []


def test_expand_label_family_no_partial_word_match():
    labs = _labels("Work", "Workshop", "Workshop/Advanced")
    result = _expand_label_family(labs, "Work")
    assert [l.name for l in result] == ["Work"]


def test_expand_label_family_sorted_alphabetically():
    labs = _labels("Z/Beta", "Z/Alpha", "Z")
    result = _expand_label_family(labs, "Z")
    assert [l.name for l in result] == ["Z", "Z/Alpha", "Z/Beta"]


def test_gmail_credentials_invalid_grant_uses_dedicated_exit_code(monkeypatch):
    def _raise_refresh_error(self, request):  # noqa: ARG001
        raise digest.RefreshError("invalid_grant: Token has been expired or revoked.")

    monkeypatch.setattr(digest.Credentials, "refresh", _raise_refresh_error)
    cfg = {
        "gmail_refresh_token": "rt",
        "gmail_client_id": "cid",
        "gmail_client_secret": "csec",
    }

    with pytest.raises(SystemExit) as exc:
        digest._gmail_credentials(cfg)

    assert exc.value.code == digest.EXIT_GMAIL_OAUTH_REFRESH_FAILED


# ── _fetch_email_items (parallel fetch) ────────────────────────────────────────

def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def _fake_message(mid: str, *, fmt: str = "full", subject: str | None = None) -> dict:
    msg = {
        "id": mid,
        "threadId": f"thread-{mid}",
        "snippet": f"snippet for {mid}",
        "payload": {
            "mimeType": "text/plain",
            "headers": [
                {"name": "Subject", "value": subject if subject is not None else f"Subject {mid}"},
                {"name": "From", "value": f"Sender {mid} <s@example.com>"},
                {"name": "Date", "value": "Sat, 11 Apr 2026 15:30:49 +0000"},
            ],
        },
    }
    # Like the real API: only format=full includes body content.
    if fmt == "full":
        msg["payload"]["body"] = {"data": _b64(f"body of {mid}")}
    return msg


class _FakeGmailService:
    """Minimal stand-in for the googleapiclient Gmail service.

    Supports users().messages().get(...).execute(num_retries=...) for both
    format=full and format=metadata. Optionally raises HttpError for specific
    ids, blocks on a barrier (to prove concurrency), records which thread used
    this service instance, and records every (msg_id, format) request in
    *request_log* (shareable across instances created by one factory).
    """

    def __init__(
        self,
        *,
        fail_ids=frozenset(),
        barrier=None,
        used_by_threads=None,
        request_log=None,
        subjects=None,
    ):
        self.fail_ids = fail_ids
        self.barrier = barrier
        self.used_by_threads = used_by_threads if used_by_threads is not None else set()
        self.request_log = request_log if request_log is not None else []
        self.subjects = subjects or {}
        self._lock = threading.Lock()

    def users(self):
        return self

    def messages(self):
        return self

    def get(self, userId, id, format, metadataHeaders=None):  # noqa: A002, ARG002
        svc = self

        class _Req:
            def execute(self, num_retries=0):  # noqa: ARG002
                with svc._lock:
                    svc.used_by_threads.add(threading.get_ident())
                    svc.request_log.append((id, format))
                if svc.barrier is not None:
                    svc.barrier.wait(timeout=5)
                if id in svc.fail_ids:
                    raise HttpError(httplib2.Response({"status": "500"}), b"server error")
                return _fake_message(id, fmt=format, subject=svc.subjects.get(id))

        return _Req()


def _logged_factory(request_log, **kwargs):
    """Service factory whose instances all append to the shared *request_log*."""
    return lambda: _FakeGmailService(request_log=request_log, **kwargs)


def test_fetch_email_items_empty_input_returns_empty():
    factory_calls = []

    def factory():
        factory_calls.append(1)
        return _FakeGmailService()

    assert _fetch_email_items(factory, []) == []
    assert factory_calls == []  # no service built when there is nothing to fetch


def test_fetch_email_items_preserves_input_order():
    ids = [f"m{i}" for i in range(10)]
    items = _fetch_email_items(lambda: _FakeGmailService(), ids, max_workers=4)
    assert [it.msg_id for it in items] == ids


def test_fetch_email_items_parses_full_message_fields():
    items = _fetch_email_items(lambda: _FakeGmailService(), ["m1"])
    item = items[0]
    assert item.subject == "Subject m1"
    assert item.from_addr == "Sender m1 <s@example.com>"
    assert item.thread_id == "thread-m1"
    assert item.snippet == "snippet for m1"
    assert item.body == "body of m1"


def test_fetch_email_items_single_message_uses_one_worker():
    services = []

    def factory():
        svc = _FakeGmailService()
        services.append(svc)
        return svc

    items = _fetch_email_items(factory, ["only"], max_workers=8)
    assert len(items) == 1
    assert len(services) == 1


def test_fetch_email_items_runs_concurrently():
    # A barrier of 3 parties only releases if 3 fetches are in flight at once.
    # Sequential execution would time out and raise BrokenBarrierError.
    barrier = threading.Barrier(3)
    ids = ["a", "b", "c"]
    items = _fetch_email_items(
        lambda: _FakeGmailService(barrier=barrier), ids, max_workers=3
    )
    assert [it.msg_id for it in items] == ids


def test_fetch_email_items_propagates_http_error():
    factory = lambda: _FakeGmailService(fail_ids={"bad"})  # noqa: E731
    with pytest.raises(HttpError):
        _fetch_email_items(factory, ["ok1", "bad", "ok2"], max_workers=2)


def test_fetch_email_items_each_thread_gets_own_service():
    services: list[_FakeGmailService] = []
    lock = threading.Lock()

    def factory():
        svc = _FakeGmailService()
        with lock:
            services.append(svc)
        return svc

    ids = [f"m{i}" for i in range(20)]
    _fetch_email_items(factory, ids, max_workers=4)

    # No more services than workers, and each instance was only ever
    # touched by a single thread (the thread-safety requirement).
    assert 1 <= len(services) <= 4
    for svc in services:
        assert len(svc.used_by_threads) == 1


# ── _fetch_email_metadata ──────────────────────────────────────────────────────

def test_fetch_email_metadata_parses_subject_and_snippet():
    meta = _fetch_email_metadata(_FakeGmailService(), "m1")
    assert meta.msg_id == "m1"
    assert meta.subject == "Subject m1"
    assert meta.snippet == "snippet for m1"


def test_fetch_email_metadata_missing_subject_falls_back():
    meta = _fetch_email_metadata(_FakeGmailService(subjects={"m1": ""}), "m1")
    assert meta.subject == "(no subject)"


def test_fetch_email_metadata_requests_metadata_format_only():
    log: list = []
    _fetch_email_metadata(_FakeGmailService(request_log=log), "m1")
    assert log == [("m1", "metadata")]


# ── _fetch_items_for_summarisation (metadata-first filtering) ──────────────────

def test_summarisation_fetch_no_keywords_skips_metadata_pass():
    log: list = []
    deduped = [("m1", "L1"), ("m2", "L2")]
    items, filtered = _fetch_items_for_summarisation(_logged_factory(log), deduped, [])
    assert filtered == 0
    assert [(it.msg_id, src) for it, src in items] == [("m1", "L1"), ("m2", "L2")]
    # No metadata requests at all — straight to full fetch.
    assert sorted(log) == [("m1", "full"), ("m2", "full")]


def test_summarisation_fetch_dropped_emails_never_fetched_full():
    log: list = []
    factory = _logged_factory(log, subjects={"spam": "Huge SALE today only"})
    deduped = [("keep1", "L"), ("spam", "L"), ("keep2", "L")]
    items, filtered = _fetch_items_for_summarisation(factory, deduped, ["sale"])

    assert filtered == 1
    assert [it.msg_id for it, _ in items] == ["keep1", "keep2"]
    # The dropped message got a metadata request but never a full fetch.
    assert ("spam", "metadata") in log
    assert ("spam", "full") not in log
    # Survivors got both.
    assert ("keep1", "full") in log
    assert ("keep2", "full") in log


def test_summarisation_fetch_filter_matches_in_snippet():
    # Snippets are "snippet for {mid}" — keyword present in every snippet.
    deduped = [("m1", "L"), ("m2", "L")]
    items, filtered = _fetch_items_for_summarisation(
        _logged_factory([]), deduped, ["snippet for m2"]
    )
    assert filtered == 1
    assert [it.msg_id for it, _ in items] == ["m1"]


def test_summarisation_fetch_filter_case_insensitive():
    factory = _logged_factory([], subjects={"m1": "UNSUBSCRIBE NOW"})
    items, filtered = _fetch_items_for_summarisation(factory, [("m1", "L")], ["unsubscribe"])
    assert filtered == 1
    assert items == []


def test_summarisation_fetch_all_dropped_returns_empty():
    factory = _logged_factory([], subjects={"a": "sale!", "b": "sale!!"})
    items, filtered = _fetch_items_for_summarisation(
        factory, [("a", "L"), ("b", "L")], ["sale"]
    )
    assert items == []
    assert filtered == 2


def test_summarisation_fetch_preserves_order_and_source_labels():
    deduped = [(f"m{i}", f"Label{i}") for i in range(8)]
    items, filtered = _fetch_items_for_summarisation(
        _logged_factory([]), deduped, ["no-match-keyword"]
    )
    assert filtered == 0
    assert [(it.msg_id, src) for it, src in items] == deduped


def test_summarisation_fetch_full_items_have_bodies():
    items, _ = _fetch_items_for_summarisation(
        _logged_factory([]), [("m1", "L")], ["no-match"]
    )
    assert items[0][0].body == "body of m1"


def test_summarisation_fetch_empty_input():
    log: list = []
    items, filtered = _fetch_items_for_summarisation(_logged_factory(log), [], ["sale"])
    assert items == []
    assert filtered == 0
    assert log == []


def test_summarisation_fetch_metadata_phase_error_propagates():
    factory = _logged_factory([], fail_ids={"bad"})
    with pytest.raises(HttpError):
        _fetch_items_for_summarisation(factory, [("ok", "L"), ("bad", "L")], ["sale"])


# ── _summarise_items (cross-label shared pool) ─────────────────────────────────

def _tagged(mid: str, parent: str, source: str | None = None) -> tuple:
    item = EmailItem(
        msg_id=mid,
        thread_id=f"t-{mid}",
        subject=f"Subject {mid}",
        from_addr="A <a@example.com>",
        date="Sat, 11 Apr 2026 15:30:49 +0000",
        snippet="s",
        body="b",
    )
    return (item, parent, source if source is not None else f"{parent}/Sub")


def _scored_for(item: EmailItem) -> ScoredSummary:
    return _make_scored(headline=f"Headline {item.msg_id}")


def test_summarise_items_empty_input():
    rows, skipped, errors = _summarise_items({}, None, [], brief_date_str="2026-06-12")
    assert rows == {} and skipped == {} and errors == {}


def test_summarise_items_groups_by_parent_label(monkeypatch):
    monkeypatch.setattr(
        digest, "_summarise", lambda cfg, client, item, *, brief_date_str: _scored_for(item)
    )
    tagged = [_tagged("a1", "P1"), _tagged("b1", "P2"), _tagged("a2", "P1")]
    rows, skipped, errors = _summarise_items({}, None, tagged, brief_date_str="d")

    assert [it.msg_id for it, _, _ in rows["P1"]] == ["a1", "a2"]
    assert [it.msg_id for it, _, _ in rows["P2"]] == ["b1"]
    assert skipped == {"P1": 0, "P2": 0}
    assert errors == {"P1": 0, "P2": 0}


def test_summarise_items_preserves_order_within_parent(monkeypatch):
    monkeypatch.setattr(
        digest, "_summarise", lambda cfg, client, item, *, brief_date_str: _scored_for(item)
    )
    # Interleave two parents heavily; order within each must survive pooling.
    tagged = [_tagged(f"m{i}", "P1" if i % 2 == 0 else "P2") for i in range(12)]
    rows, _, _ = _summarise_items({}, None, tagged, brief_date_str="d", max_workers=4)

    assert [it.msg_id for it, _, _ in rows["P1"]] == [f"m{i}" for i in range(0, 12, 2)]
    assert [it.msg_id for it, _, _ in rows["P2"]] == [f"m{i}" for i in range(1, 12, 2)]


def test_summarise_items_passes_source_label_through(monkeypatch):
    monkeypatch.setattr(
        digest, "_summarise", lambda cfg, client, item, *, brief_date_str: _scored_for(item)
    )
    tagged = [_tagged("m1", "P1", source="P1/Lenny")]
    rows, _, _ = _summarise_items({}, None, tagged, brief_date_str="d")
    assert rows["P1"][0][2] == "P1/Lenny"


def test_summarise_items_counts_skips_per_parent(monkeypatch):
    def fake(cfg, client, item, *, brief_date_str):
        return None if item.msg_id.startswith("skip") else _scored_for(item)

    monkeypatch.setattr(digest, "_summarise", fake)
    tagged = [
        _tagged("keep1", "P1"),
        _tagged("skip1", "P1"),
        _tagged("skip2", "P2"),
    ]
    rows, skipped, errors = _summarise_items({}, None, tagged, brief_date_str="d")

    assert skipped == {"P1": 1, "P2": 1}
    assert errors == {"P1": 0, "P2": 0}
    assert [it.msg_id for it, _, _ in rows["P1"]] == ["keep1"]
    assert rows["P2"] == []


def test_summarise_items_counts_errors_per_parent_and_continues(monkeypatch):
    def fake(cfg, client, item, *, brief_date_str):
        if item.msg_id == "boom":
            raise RuntimeError("gemini exploded")
        return _scored_for(item)

    monkeypatch.setattr(digest, "_summarise", fake)
    tagged = [_tagged("ok1", "P1"), _tagged("boom", "P1"), _tagged("ok2", "P2")]
    rows, skipped, errors = _summarise_items({}, None, tagged, brief_date_str="d")

    # One failure must not abort the rest.
    assert errors == {"P1": 1, "P2": 0}
    assert [it.msg_id for it, _, _ in rows["P1"]] == ["ok1"]
    assert [it.msg_id for it, _, _ in rows["P2"]] == ["ok2"]


def test_summarise_items_all_skipped_parent_keeps_empty_entry(monkeypatch):
    monkeypatch.setattr(digest, "_summarise", lambda *a, **k: None)
    rows, skipped, _ = _summarise_items(
        {}, None, [_tagged("m1", "OnlyParent")], brief_date_str="d"
    )
    assert rows == {"OnlyParent": []}
    assert skipped == {"OnlyParent": 1}


def test_summarise_items_runs_across_labels_concurrently(monkeypatch):
    # 4 items split across 2 labels; barrier of 4 only releases if all four
    # summarisations are in flight simultaneously — i.e. items from different
    # labels share one pool. Per-label pooling (2 at a time) would raise
    # BrokenBarrierError on timeout.
    barrier = threading.Barrier(4)

    def fake(cfg, client, item, *, brief_date_str):
        barrier.wait(timeout=5)
        return _scored_for(item)

    monkeypatch.setattr(digest, "_summarise", fake)
    tagged = [
        _tagged("a1", "P1"),
        _tagged("a2", "P1"),
        _tagged("b1", "P2"),
        _tagged("b2", "P2"),
    ]
    rows, _, errors = _summarise_items({}, None, tagged, brief_date_str="d", max_workers=4)

    assert errors == {"P1": 0, "P2": 0}
    assert len(rows["P1"]) == 2 and len(rows["P2"]) == 2


def test_summarise_items_passes_brief_date_and_clients_through(monkeypatch):
    seen = []

    def fake(cfg, client, item, *, brief_date_str):
        seen.append((cfg, client, brief_date_str))
        return _scored_for(item)

    monkeypatch.setattr(digest, "_summarise", fake)
    cfg_sentinel, client_sentinel = object(), object()
    _summarise_items(
        cfg_sentinel, client_sentinel, [_tagged("m1", "P")], brief_date_str="2026-06-12"
    )
    assert seen == [(cfg_sentinel, client_sentinel, "2026-06-12")]


# ── _gmail_open_url ────────────────────────────────────────────────────────────

def test_gmail_open_url_format():
    assert _gmail_open_url("abc123") == "https://mail.google.com/mail/u/0/#all/abc123"


def test_gmail_open_url_contains_thread_id():
    assert "1234abcd" in _gmail_open_url("1234abcd")


# ── _extract_display_name ──────────────────────────────────────────────────────

def test_extract_display_name_standard_format():
    assert _extract_display_name("ByteByteGo <bytebytego@substack.com>") == "ByteByteGo"


def test_extract_display_name_quoted_name():
    assert _extract_display_name('"Paweł from Product Compass" <p@sub.com>') == "Paweł from Product Compass"


def test_extract_display_name_name_with_spaces():
    result = _extract_display_name("Guillermo Flor from Product Market Fit <g@sub.com>")
    assert result == "Guillermo Flor from Product Market Fit"


def test_extract_display_name_no_angle_brackets():
    assert _extract_display_name("just@email.com") == "just@email.com"


def test_extract_display_name_strips_whitespace():
    assert _extract_display_name("  TLDR  <dan@tldrnewsletter.com>") == "TLDR"


# ── _normalize_date ────────────────────────────────────────────────────────────

def test_normalize_date_rfc2822():
    assert _normalize_date("Sat, 11 Apr 2026 15:30:49 +0000") == "11 Apr 2026"


def test_normalize_date_with_offset():
    assert _normalize_date("Mon, 06 Apr 2026 12:40:49 +0530") == "6 Apr 2026"


def test_normalize_date_no_leading_zero_on_day():
    result = _normalize_date("Wed, 08 Apr 2026 10:19:10 +0000")
    assert result == "8 Apr 2026"
    assert not result.startswith("0")


def test_normalize_date_unparseable_returns_raw():
    raw = "not a real date"
    assert _normalize_date(raw) == raw


# ── _normalize_tags ────────────────────────────────────────────────────────────

def test_normalize_tags_adds_hash_prefix():
    assert _normalize_tags(["openai", "anthropic"]) == ["#openai", "#anthropic"]


def test_normalize_tags_strips_existing_hash():
    assert _normalize_tags(["#openai"]) == ["#openai"]


def test_normalize_tags_lowercases():
    assert _normalize_tags(["OpenAI"]) == ["#openai"]


def test_normalize_tags_spaces_and_underscores_to_kebab():
    assert _normalize_tags(["Prompt Engineering", "ai_agents"]) == [
        "#prompt-engineering",
        "#ai-agents",
    ]


def test_normalize_tags_strips_invalid_chars():
    assert _normalize_tags(["c++!", "a/b"]) == ["#c", "#ab"]


def test_normalize_tags_drops_none_placeholders():
    assert _normalize_tags(["None", "N/A", "", "  "]) == []


def test_normalize_tags_empty_and_none_input():
    assert _normalize_tags([]) == []
    assert _normalize_tags(None) == []  # type: ignore[arg-type]


# ── _scored_summary_from_payload ───────────────────────────────────────────────

def _payload(**overrides) -> ArticleSummaryPayload:
    base = dict(
        skip=False,
        theme="AI product strategy & agents",
        read_minutes=3,
        headline="Anthropic surpasses OpenAI in enterprise revenue",
        tldr="Anthropic reached a $30B run-rate, overtaking OpenAI's $24B.",
        key_insight="Enterprise positioning now beats consumer scale on revenue.",
        main_points=["Run-rate hit $30B.", "Procurement teams prefer safety positioning."],
        topics=["ai-industry", "revenue"],
        companies=["Anthropic", "openai"],
    )
    base.update(overrides)
    return ArticleSummaryPayload(**base)


def test_payload_skip_returns_none():
    assert _scored_summary_from_payload(_payload(skip=True)) is None


def test_payload_maps_all_fields():
    s = _scored_summary_from_payload(_payload())
    assert s is not None
    assert s.headline == "Anthropic surpasses OpenAI in enterprise revenue"
    assert s.theme == "AI product strategy & agents"
    assert s.read_minutes == 3
    assert "$30B" in s.tldr
    assert "Enterprise positioning" in s.key_insight
    assert len(s.main_points) == 2


def test_payload_read_minutes_clamped():
    assert _scored_summary_from_payload(_payload(read_minutes=1)).read_minutes == 2
    assert _scored_summary_from_payload(_payload(read_minutes=99)).read_minutes == 4


def test_payload_unknown_theme_normalized_to_default():
    s = _scored_summary_from_payload(_payload(theme="Quantum Gardening"))
    assert s.theme == "AI Product Management"


def test_payload_theme_case_insensitive_normalization():
    s = _scored_summary_from_payload(_payload(theme="vibe coding"))
    assert s.theme == "Vibe coding"


def test_payload_empty_headline_gets_placeholder():
    s = _scored_summary_from_payload(_payload(headline="  "))
    assert s.headline == "(untitled)"


def test_payload_blank_main_points_dropped():
    s = _scored_summary_from_payload(_payload(main_points=["Real point.", " ", ""]))
    assert s.main_points == ["Real point."]


def test_payload_tags_normalized_to_hashtags():
    s = _scored_summary_from_payload(_payload())
    assert s.topics == ["#ai-industry", "#revenue"]
    assert s.companies == ["#anthropic", "#openai"]


def test_payload_defaults_are_safe():
    # A minimal valid payload (model omitted optional fields entirely).
    s = _scored_summary_from_payload(ArticleSummaryPayload())
    assert s is not None
    assert s.read_minutes == 3
    assert s.main_points == [] and s.topics == [] and s.companies == []


# ── _parse_structured_response / _summarise ────────────────────────────────────

class _FakeGeminiResponse:
    def __init__(self, parsed=None, text=""):
        self.parsed = parsed
        self.text = text


class _FakeGeminiClient:
    """Mimics client.models.generate_content(...) returning a fixed response."""

    def __init__(self, response):
        self._response = response
        self.calls: list[dict] = []

    @property
    def models(self):
        return self

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


_SUMMARISE_CFG = {"gemini_model": "gemini-test", "persona": "a PM"}


def test_parse_structured_response_prefers_sdk_parsed_object():
    payload = _payload()
    resp = _FakeGeminiResponse(parsed=payload, text="ignored")
    assert _parse_structured_response(resp, ArticleSummaryPayload) is payload


def test_parse_structured_response_accepts_parsed_dict():
    resp = _FakeGeminiResponse(parsed={"skip": True})
    out = _parse_structured_response(resp, ArticleSummaryPayload)
    assert isinstance(out, ArticleSummaryPayload)
    assert out.skip is True


def test_parse_structured_response_falls_back_to_json_text():
    resp = _FakeGeminiResponse(parsed=None, text='{"headline": "From text", "skip": false}')
    out = _parse_structured_response(resp, ArticleSummaryPayload)
    assert out.headline == "From text"


def test_parse_structured_response_empty_raises():
    with pytest.raises(ValueError):
        _parse_structured_response(_FakeGeminiResponse(parsed=None, text=""), ArticleSummaryPayload)


def test_parse_structured_response_garbage_json_raises():
    resp = _FakeGeminiResponse(parsed=None, text="not json at all")
    with pytest.raises(Exception):
        _parse_structured_response(resp, ArticleSummaryPayload)


def test_summarise_returns_scored_summary():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_payload()))
    result = _summarise(_SUMMARISE_CFG, client, _make_item(), brief_date_str="2026-06-12")
    assert isinstance(result, ScoredSummary)
    assert result.headline == "Anthropic surpasses OpenAI in enterprise revenue"


def test_summarise_skip_payload_returns_none():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_payload(skip=True)))
    assert _summarise(_SUMMARISE_CFG, client, _make_item(), brief_date_str="d") is None


def test_summarise_requests_structured_json_output():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_payload()))
    _summarise(_SUMMARISE_CFG, client, _make_item(), brief_date_str="d")
    config = client.calls[0]["config"]
    assert config["response_mime_type"] == "application/json"
    assert config["response_schema"] is ArticleSummaryPayload
    assert client.calls[0]["model"] == "gemini-test"


def test_summarise_prompt_contains_email_and_persona():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_payload()))
    _summarise(_SUMMARISE_CFG, client, _make_item(subject="Unique subject 42"), brief_date_str="d")
    prompt = client.calls[0]["contents"]
    assert "Unique subject 42" in prompt
    assert "a PM" in prompt
    for theme in digest.THEME_SECTION_ORDER:
        assert theme in prompt


def test_summarise_unparseable_response_raises():
    # Counted as a per-email gemini_error by _summarise_items; must raise, not
    # silently inject garbage into the brief (the old fallback behaviour).
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=None, text="oops"))
    with pytest.raises(Exception):
        _summarise(_SUMMARISE_CFG, client, _make_item(), brief_date_str="d")


def test_summarise_retries_transient_server_errors(monkeypatch):
    monkeypatch.setattr(digest.time, "sleep", lambda s: None)
    attempts = {"n": 0}

    class _FlakyClient(_FakeGeminiClient):
        def generate_content(self, *, model, contents, config):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise digest.genai_errors.ServerError(503, {"error": {"message": "overloaded"}})
            return _FakeGeminiResponse(parsed=_payload())

    result = _summarise(_SUMMARISE_CFG, _FlakyClient(None), _make_item(), brief_date_str="d")
    assert isinstance(result, ScoredSummary)
    assert attempts["n"] == 3


# ── _render_key_numbers / _generate_key_numbers_markdown ───────────────────────

def _kn(*pairs) -> KeyNumbersPayload:
    return KeyNumbersPayload(numbers=[KeyNumberPayload(stat=s, context=c) for s, c in pairs])


def test_render_key_numbers_formats_blockquotes():
    out = _render_key_numbers(_kn(("42%", "Context one."), ("$3.2B", "Context two.")))
    assert out == "> **42%** — Context one.\n> **$3.2B** — Context two."


def test_render_key_numbers_caps_at_three():
    out = _render_key_numbers(
        _kn(("1%", "a."), ("2%", "b."), ("3%", "c."), ("4%", "d."))
    )
    assert out.count("\n") == 2
    assert "4%" not in out


def test_render_key_numbers_drops_non_numeric_stats():
    out = _render_key_numbers(
        _kn(("a launch window", "Not numeric."), ("42%", "ok."), ("$1B", "ok."))
    )
    assert "launch window" not in out
    assert "42%" in out


def test_render_key_numbers_fewer_than_two_returns_empty():
    assert _render_key_numbers(_kn(("42%", "Only one."))) == ""
    assert _render_key_numbers(_kn()) == ""
    assert _render_key_numbers(_kn(("no digits", "x."), ("also none", "y."))) == ""


def test_render_key_numbers_blank_context_dropped():
    assert _render_key_numbers(_kn(("42%", "  "), ("7x", "ok."))) == ""


def test_generate_key_numbers_markdown_happy_path():
    client = _FakeGeminiClient(
        _FakeGeminiResponse(parsed=_kn(("42%", "Context."), ("$9B", "More context.")))
    )
    rows = [(_make_item(), _make_scored(tldr="Revenue grew 42% to $9B."), "L")]
    out = _generate_key_numbers_markdown(_SUMMARISE_CFG, client, rows, "2026-06-12")
    assert "> **42%** — Context." in out
    config = client.calls[0]["config"]
    assert config["response_schema"] is digest.KeyNumbersPayload


def test_generate_key_numbers_markdown_empty_rows_no_call():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_kn()))
    assert _generate_key_numbers_markdown(_SUMMARISE_CFG, client, [], "d") == ""
    assert client.calls == []


def test_generate_key_numbers_markdown_no_digits_in_excerpts_skips_call():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=_kn()))
    rows = [
        (
            _make_item(),
            _make_scored(
                headline="No numbers here",
                tldr="Purely qualitative.",
                key_insight="Nothing numeric.",
                main_points=["All prose."],
            ),
            "L",
        )
    ]
    assert _generate_key_numbers_markdown(_SUMMARISE_CFG, client, rows, "d") == ""
    assert client.calls == []


def test_generate_key_numbers_markdown_unparseable_returns_empty():
    client = _FakeGeminiClient(_FakeGeminiResponse(parsed=None, text="garbage"))
    rows = [(_make_item(), _make_scored(tldr="Grew 42%."), "L")]
    assert _generate_key_numbers_markdown(_SUMMARISE_CFG, client, rows, "d") == ""


# ── helpers ────────────────────────────────────────────────────────────────────

def _make_item(subject: str = "Test Subject") -> EmailItem:
    return EmailItem(
        msg_id="msg1",
        thread_id="thread1",
        subject=subject,
        from_addr="ByteByteGo <bytebytego@substack.com>",
        date="Sat, 11 Apr 2026 15:30:49 +0000",
        snippet="Short preview of the email.",
        body="Full body text of the email goes here.",
    )


def _make_scored(
    headline: str = "A great insight on product thinking",
    theme: str = "AI Product Management",
    read_minutes: int = 3,
    tldr: str = "A concise high-level summary.",
    key_insight: str = "The single most useful takeaway.",
    main_points: list | None = None,
    topics: list | None = None,
    companies: list | None = None,
) -> ScoredSummary:
    return ScoredSummary(
        headline=headline,
        theme=theme,
        read_minutes=read_minutes,
        tldr=tldr,
        key_insight=key_insight,
        main_points=main_points if main_points is not None else ["Point one.", "Point two."],
        topics=topics if topics is not None else ["#ai-agents"],
        companies=companies if companies is not None else ["#openai"],
    )


# ── _email_to_markdown_section ─────────────────────────────────────────────────

def test_email_to_markdown_section_headline_as_h3():
    md = _email_to_markdown_section(_make_item(), _make_scored(headline="My Headline"), "L")
    assert "### My Headline" in md


def test_email_to_markdown_section_shows_display_name_not_raw_address():
    md = _email_to_markdown_section(_make_item(), _make_scored(), "L")
    assert "ByteByteGo" in md
    assert "bytebytego@substack.com" not in md


def test_email_to_markdown_section_shows_normalized_date():
    md = _email_to_markdown_section(_make_item(), _make_scored(), "L")
    assert "11 Apr 2026" in md
    assert "+0000" not in md


def test_email_to_markdown_section_shows_label_and_read_time():
    md = _email_to_markdown_section(_make_item(), _make_scored(read_minutes=3), "Education/Newsletter")
    assert "Education/Newsletter" in md
    assert "⏱ 3 min read" in md


def test_email_to_markdown_section_topic_hashtags():
    scored = _make_scored(topics=["#prompt-engineering", "#ai-agents"])
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "topic: #prompt-engineering #ai-agents" in md


def test_email_to_markdown_section_company_hashtags():
    scored = _make_scored(companies=["#openai", "#anthropic"])
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "company: #openai #anthropic" in md


def test_email_to_markdown_section_no_hashtag_line_when_empty():
    scored = _make_scored(topics=[], companies=[])
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "topic:" not in md
    assert "company:" not in md


def test_email_to_markdown_section_tldr_section():
    scored = _make_scored(tldr="Core insight sentence here.")
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "**TL;DR**" in md
    assert "Core insight sentence here." in md


def test_email_to_markdown_section_main_points():
    scored = _make_scored(main_points=["Alpha is first.", "Beta is second."])
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "**Main points**" in md
    assert "- Alpha is first." in md
    assert "- Beta is second." in md


def test_email_to_markdown_section_no_main_points_header_when_empty():
    scored = _make_scored(main_points=[])
    md = _email_to_markdown_section(_make_item(), scored, "L")
    assert "**Main points**" not in md


def test_email_to_markdown_section_gmail_link_last():
    md = _email_to_markdown_section(_make_item(), _make_scored(), "L")
    assert "[Open in Gmail →]" in md
    assert "thread1" in md
    assert md.index("Open in Gmail") > md.index("TL;DR")


def test_email_to_markdown_section_key_insight_block():
    md = _email_to_markdown_section(_make_item(), _make_scored(key_insight="Remember this."), "L")
    assert "**Key insight**" in md
    assert "Remember this." in md


def test_email_to_markdown_section_no_urgency_icons():
    md = _email_to_markdown_section(_make_item(), _make_scored(), "L")
    assert "🔴" not in md
    assert "🟡" not in md
    assert "⚪" not in md


def test_email_to_markdown_section_no_relevance_score():
    """Score field (e.g. '4/5') must no longer appear in sections."""
    md = _email_to_markdown_section(_make_item(), _make_scored(), "L")
    assert "/5" not in md


# ── _build_daily_brief_markdown ────────────────────────────────────────────────

def test_build_daily_brief_markdown_has_frontmatter():
    md = _build_daily_brief_markdown([], date_str="2024-01-01", key_numbers_markdown="")
    assert md.startswith("---\n")
    assert "date: 2024-01-01" in md


def test_build_daily_brief_markdown_has_title():
    md = _build_daily_brief_markdown([], date_str="2024-01-15", key_numbers_markdown="")
    assert "# Daily Brief — 2024-01-15" in md


def test_build_daily_brief_markdown_has_key_numbers_section():
    md = _build_daily_brief_markdown([], date_str="2024-01-01", key_numbers_markdown="")
    assert "## Key numbers" in md


def test_build_daily_brief_markdown_key_numbers_custom_content():
    kn = "> **40%** — Share of enterprise pilots won by vendor X."
    md = _build_daily_brief_markdown([], date_str="2024-01-01", key_numbers_markdown=kn)
    assert "40%" in md


def test_build_daily_brief_markdown_theme_index_table():
    rows = [(_make_item(), _make_scored(headline="AI strategy insight", theme="AI Models"), "L")]
    md = _build_daily_brief_markdown([("Education", rows)], date_str="2024-01-01", key_numbers_markdown="")
    assert "## Today's reading" in md
    assert "| Theme | Article | Source | Read time |" in md
    assert "AI strategy insight" in md
    assert "AI Models" in md


def test_build_daily_brief_markdown_index_uses_display_name():
    rows = [(_make_item(), _make_scored(theme="Vibe coding"), "L")]
    md = _build_daily_brief_markdown([("Education", rows)], date_str="2024-01-01", key_numbers_markdown="")
    table_part = md.split("## Today's reading")[1].split("## Vibe coding")[0]
    assert "ByteByteGo" in table_part
    assert "bytebytego@substack.com" not in table_part


def test_build_daily_brief_markdown_theme_section_contains_article():
    rows = [(_make_item(), _make_scored(headline="My article", theme="Vibe coding"), "L")]
    md = _build_daily_brief_markdown([("Education", rows)], date_str="2024-01-01", key_numbers_markdown="")
    assert "## Vibe coding" in md
    assert "### My article" in md


def test_build_daily_brief_markdown_multiple_articles_same_theme_sorted():
    item_a = _make_item()
    item_b = EmailItem(
        msg_id="msg2",
        thread_id="thread2",
        subject="Older",
        from_addr="ByteByteGo <bytebytego@substack.com>",
        date="Fri, 10 Apr 2026 12:00:00 +0000",
        snippet="s",
        body="b",
    )
    rows = [
        (item_a, _make_scored(headline="Newer piece", theme="AI Models"), "L"),
        (item_b, _make_scored(headline="Older piece", theme="AI Models"), "L"),
    ]
    md = _build_daily_brief_markdown([("L", rows)], date_str="2024-01-01", key_numbers_markdown="")
    theme_block = md.split("## AI Models")[1]
    assert theme_block.index("### Newer piece") < theme_block.index("### Older piece")


def test_build_daily_brief_markdown_empty_placeholder():
    md = _build_daily_brief_markdown([("Education", [])], date_str="2024-01-01", key_numbers_markdown="")
    assert "No qualifying emails" in md


def test_build_daily_brief_markdown_multiple_labels_merge_by_theme():
    rows1 = [(_make_item(), _make_scored(headline="Headline A", theme="AI Models"), "L1")]
    item_b = EmailItem(
        msg_id="m2",
        thread_id="t2",
        subject="S2",
        from_addr="Other <o@example.com>",
        date="Sat, 11 Apr 2026 16:00:00 +0000",
        snippet="x",
        body="y",
    )
    rows2 = [(item_b, _make_scored(headline="Headline B", theme="Vibe coding"), "L2")]
    md = _build_daily_brief_markdown(
        [("Label1", rows1), ("Label2", rows2)], date_str="2024-01-01", key_numbers_markdown=""
    )
    assert "## AI Models" in md
    assert "## Vibe coding" in md
    assert "Headline A" in md
    assert "Headline B" in md


def test_build_daily_brief_markdown_reading_before_theme_body():
    rows = [(_make_item(), _make_scored(headline="Test", theme="AI Models"), "L")]
    md = _build_daily_brief_markdown([("Education", rows)], date_str="2024-01-01", key_numbers_markdown="")
    assert md.index("Today's reading") < md.index("## AI Models")


def test_build_daily_brief_markdown_no_relevance_anywhere():
    """Relevance scores must not appear anywhere in the document."""
    rows = [(_make_item(), _make_scored(), "L")]
    md = _build_daily_brief_markdown([("Education", rows)], date_str="2024-01-01", key_numbers_markdown="")
    assert "/5" not in md


def test_make_gemini_client_targets_v1beta(monkeypatch):
    captured: dict = {}

    class _Capture:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(digest.genai, "Client", _Capture)
    digest._make_gemini_client("test-key")

    assert captured["api_key"] == "test-key"
    assert captured["http_options"].api_version == "v1beta"


def test_gemini_batch_failed_when_every_attempt_errors():
    assert digest._gemini_batch_failed(3, 3) is True


def test_gemini_batch_failed_false_when_nothing_was_sent():
    assert digest._gemini_batch_failed(0, 0) is False


def test_gemini_batch_failed_false_when_any_call_succeeded():
    assert digest._gemini_batch_failed(3, 0) is False
    assert digest._gemini_batch_failed(3, 2) is False
