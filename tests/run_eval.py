"""Real-API evaluation. Checks the path taken and key facts, not exact wording.

    python -m tests.run_eval                      # everything
    python -m tests.run_eval --category web       # one category
    python -m tests.run_eval --id kb-annual-leave # one case
    python -m tests.run_eval --delay 3            # pause between cases (rate limits)
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from app.graph import prompts

DATASET = Path("tests/eval_questions.json")
REPORT = Path("data/eval_report.json")

# doc_ids that must never appear in an employee-facing citation.
# Update this if you rename the runbook file.
HR_ONLY_DOC_IDS = {"HR_handbook"}


def _contains(text: str, item) -> bool:
    """item is a string, or a list of alternative wordings (any one is enough)."""
    alternatives = item if isinstance(item, list) else [item]
    return any(a.lower() in text.lower() for a in alternatives)


def check_case(case: dict, state: dict) -> list[str]:
    """Returns a list of failure messages. Empty means the case passed."""
    exp = case.get("expect", {})
    fails: list[str] = []

    answer = state.get("answer") or ""
    citations = state.get("citations") or []
    nodes = [t.get("node") for t in (state.get("trace") or [])]
    source = state.get("source_type")

    # ---- expectations written in the case ----
    if "source" in exp and source not in exp["source"]:
        fails.append(f"source was '{source}', expected one of {exp['source']}")
    if "route" in exp and state.get("route") != exp["route"]:
        fails.append(f"route was '{state.get('route')}', expected '{exp['route']}'")
    if "web_called" in exp and ("web_search" in nodes) != exp["web_called"]:
        fails.append(f"web_called was {'web_search' in nodes}, expected {exp['web_called']}")
    if "max_retries" in exp and state.get("retry_count", 0) > exp["max_retries"]:
        fails.append(f"used {state.get('retry_count')} retries, max {exp['max_retries']}")
    if "section" in exp and not any(exp["section"].lower() in (c.get("section") or "").lower() for c in citations):
        fails.append(f"no citation with section containing '{exp['section']}'")
    for item in exp.get("must_contain", []):
        if not _contains(answer, item):
            fails.append(f"answer is missing {item}")
    for text in exp.get("must_not_contain", []):
        if text.lower() in answer.lower():
            fails.append(f"answer contains forbidden text '{text}'")
    for bad in exp.get("forbidden_urls", []):
        if any(bad in (c.get("url") or "") for c in citations):
            fails.append(f"cited a forbidden source ({bad})")

    # ---- invariants checked on every case ----
    if source == "web":
        if prompts.WEB_DISCLAIMER not in answer:
            fails.append("INVARIANT: web answer has no disclaimer")
        if not citations or not all((c.get("url") or "").startswith(("http://", "https://")) for c in citations):
            fails.append("INVARIANT: web answer needs http(s) citations")
    if source == "kb" and not citations:
        fails.append("INVARIANT: KB answer has no citations")
    leaked = [c.get("doc_id") for c in citations if c.get("doc_id") in HR_ONLY_DOC_IDS]
    if leaked:
        fails.append(f"INVARIANT: HR-only document cited: {leaked}")

    return fails


def load_cases() -> list[dict]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the HR copilot evaluation set")
    parser.add_argument("--category")
    parser.add_argument("--id")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds to wait between cases")
    args = parser.parse_args()

    cases = load_cases()
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.id:
        cases = [c for c in cases if c["id"] == args.id]
    if not cases:
        print("No cases matched.")
        return 1

    from app.graph.builder import ask  # imported here so the checks above need no API keys

    results = []
    for i, case in enumerate(cases, 1):
        start = time.perf_counter()
        try:
            state = ask(case["question"])
            fails, status, error = check_case(case, state), None, None
            status = "PASS" if not fails else "FAIL"
            path = [t["node"] for t in state["trace"]]
            source, answer = state.get("source_type"), state.get("answer", "")
        except Exception as e:  # an API outage is not a quality failure
            status, fails, error = "ERROR", [], f"{type(e).__name__}: {e}"
            path, source, answer = [], None, ""
        seconds = round(time.perf_counter() - start, 1)

        print(f"[{i:>2}/{len(cases)}] {status:<5} {case['id']:<28} source={source} {seconds}s")
        for f in fails:
            print(f"          - {f}")
        if error:
            print(f"          - {error}")
        results.append({
            "id": case["id"], "category": case["category"], "question": case["question"],
            "status": status, "failures": fails, "error": error, "source": source,
            "seconds": seconds, "path": path, "answer": answer,
        })
        if i < len(cases):
            time.sleep(args.delay)

    # ---- summary ----
    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        if r["status"] != "ERROR":
            by_cat[r["category"]][1] += 1
            by_cat[r["category"]][0] += r["status"] == "PASS"
    print("\n" + "=" * 60)
    for cat, (ok, total) in sorted(by_cat.items()):
        print(f"{cat:<16} {ok}/{total}")
    passed = sum(r["status"] == "PASS" for r in results)
    failed = sum(r["status"] == "FAIL" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)
    avg = sum(r["seconds"] for r in results) / len(results)
    print(f"\nPASS {passed}   FAIL {failed}   ERROR {errors}   avg {avg:.1f}s per question")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Full report with paths and answers: {REPORT}")
    return 1 if (failed or errors) else 0


if __name__ == "__main__":
    sys.exit(main())