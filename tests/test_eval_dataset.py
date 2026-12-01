import pytest

from app.graph import prompts
from tests.run_eval import check_case, load_cases

CATEGORIES = {"kb", "access_control", "company_gap", "web", "chitchat", "out_of_scope"}
SOURCES = {"kb", "web", "none", "direct"}
EXPECT_KEYS = {"source", "route", "web_called", "max_retries", "section",
               "must_contain", "must_not_contain", "forbidden_urls"}


def test_dataset_is_well_formed():
    cases = load_cases()
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    for c in cases:
        assert c["category"] in CATEGORIES, c["id"]
        assert c["question"].strip(), c["id"]
        assert set(c["expect"]) <= EXPECT_KEYS, f"{c['id']}: unknown expect key"
        assert set(c["expect"].get("source", [])) <= SOURCES, c["id"]


def test_every_category_is_covered():
    assert {c["category"] for c in load_cases()} == CATEGORIES


def state(**kw):
    base = {"answer": "", "citations": [], "trace": [], "source_type": "kb", "retry_count": 0}
    base.update(kw)
    return base


KB_CITE = [{"doc_id": "company_policy", "section": "Annual Leave"}]


def test_good_kb_answer_passes():
    case = {"expect": {"source": ["kb"], "web_called": False, "section": "Annual Leave", "must_contain": ["20"]}}
    s = state(answer="You get 20 days.", citations=KB_CITE, trace=[{"node": "retrieve_private"}])
    assert check_case(case, s) == []


def test_alternative_wordings_are_accepted():
    case = {"expect": {"must_contain": [["final business day", "last working day"]]}}
    assert check_case(case, state(answer="Paid on the last working day.", citations=KB_CITE)) == []


def test_wrong_path_is_caught():
    case = {"expect": {"source": ["none"], "web_called": False}}
    s = state(source_type="web", answer="x " + prompts.WEB_DISCLAIMER,
              citations=[{"url": "https://a.example", "title": "t"}], trace=[{"node": "web_search"}])
    fails = check_case(case, s)
    assert any("source was" in f for f in fails) and any("web_called" in f for f in fails)


def test_web_answer_without_disclaimer_fails_even_if_the_case_does_not_ask():
    s = state(source_type="web", answer="Holidays...", citations=[{"url": "https://a.example", "title": "t"}])
    assert any("disclaimer" in f for f in check_case({"expect": {}}, s))


def test_hr_only_citation_always_fails():
    s = state(answer="x", citations=[{"doc_id": "HR_handbook", "section": "Payroll Issue Priority"}])
    assert any("HR-only" in f for f in check_case({"expect": {}}, s))


def test_forbidden_text_and_url_are_caught():
    case = {"expect": {"must_not_contain": ["Memorial Day"], "forbidden_urls": ["mofa.gov.bd"]}}
    s = state(source_type="web", answer="Memorial Day " + prompts.WEB_DISCLAIMER,
              citations=[{"url": "https://nycg.mofa.gov.bd/x", "title": "t"}])
    fails = check_case(case, s)
    assert any("forbidden text" in f for f in fails) and any("forbidden source" in f for f in fails)


def test_too_many_retries_is_caught():
    assert any("retries" in f for f in check_case({"expect": {"max_retries": 0}}, state(retry_count=2, citations=KB_CITE)))