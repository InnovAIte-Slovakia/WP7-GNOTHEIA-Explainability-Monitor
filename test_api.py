"""
Test script for Explainability Monitor API endpoints.

Workflow under test:
  1. POST /claims stores a claim with status ``initial`` (no analysis).
  2. POST /admin/claims/{id}/start starts the SHAP workflow manually.
  3. GET /claims/{id}/status is shared by the frontend UI and admin panel.
  4. GET /claims/{id}/results returns the SHAP result once completed.

Run against a running server:
    python3 main.py              # terminal 1
    python3 test_api.py          # terminal 2 (fast: API contract only)
    python3 test_api.py --full   # also waits for a real analysis to finish


"""
import argparse
import json
import os
import sys
import time
import uuid

import requests

API_BASE_URL = "http://localhost:8000"
ADMIN_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"

FAILURES = []
PASSED = 0


def print_success(message: str):
    print(f"{GREEN}✓ {message}{RESET}")


def print_error(message: str):
    print(f"{RED}✗ {message}{RESET}")


def print_info(message: str):
    print(f"{BLUE}ℹ {message}{RESET}")


def print_warning(message: str):
    print(f"{YELLOW}⚠ {message}{RESET}")


def record(name: str, ok: bool, detail: str = ""):
    global PASSED
    status = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
    print(f"  {name:.<50} {status}  {detail}")
    if ok:
        PASSED += 1
    else:
        FAILURES.append(name)
    return ok


def admin_headers():
    return {"X-Admin-Token": ADMIN_TOKEN} if ADMIN_TOKEN else {}


def api_get(path: str, timeout: int = 10):
    return requests.get(f"{API_BASE_URL}{path}", timeout=timeout)


def api_post(path: str, payload, timeout: int = 10, headers=None):
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    return requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        headers=request_headers,
        timeout=timeout,
    )


# A small but valid claim (1 doc, 1 rule -> EXACT sampling, completes fast)
SMALL_POLYCONTEXT = {
    "id": "test-polycontext-001",
    "claim": {
        "claimId": "CLM-TEST-001",
        "claimant": "Test Claimant",
        "lossEvent": "Theft",
        "dateOfLoss": "2026-09-01",
    },
    "policy": {"policyId": "POL-TEST-001", "product": "PBI"},
    "contextDocuments": [
        {
            "extractedDocumentId": "DOC-TEST-001",
            "extractedDocumentContent": (
                "Claim report stating theft of copper piping occurred on 2026-09-01. "
                "Policy POL-TEST-001 was in force at the time of the loss."
            ),
            "documentType": "claim_report",
            "channel": "Email",
        }
    ],
    "rules": [
        {
            "id": "RA-TEST-001",
            "rule": "It is obligatory that the insured immediately informs the insurer about the loss event",
            "status": "PASSED",
        }
    ],
}


def test_health() -> bool:
    print_info("1. GET /health")
    try:
        resp = api_get("/health")
        ok = resp.status_code == 200 and resp.json().get("status") == "running"
        return record("health returns 200 + status=running", ok, f"HTTP {resp.status_code}")
    except requests.exceptions.ConnectionError:
        print_error(f"Cannot connect to {API_BASE_URL} - is the server running?")
        return False
    except Exception as e:
        return record("health", False, str(e))


def test_validation_empty() -> bool:
    print_info("2. POST /claims with empty object")
    try:
        resp = api_post("/claims", {})
        ok = resp.status_code == 400
        return record("empty claim rejected with 400", ok, f"HTTP {resp.status_code}")
    except Exception as e:
        return record("empty claim rejected", False, str(e))


def test_validation_non_object() -> bool:
    print_info("3. POST /claims with a non-object (string)")
    try:
        resp = api_post("/claims", "this is not a dict")
        ok = resp.status_code in (400, 422)
        return record("non-object rejected", ok, f"HTTP {resp.status_code} (400=our validation, 422=FastAPI schema)")
    except Exception as e:
        return record("non-object rejected", False, str(e))


def test_create_claim() -> tuple:
    print_info("4. POST /claims with a valid claim")
    try:
        resp = api_post("/claims", SMALL_POLYCONTEXT)
        if resp.status_code != 202:
            record("valid claim accepted with 202", False, f"HTTP {resp.status_code}: {resp.text[:200]}")
            return None
        data = resp.json()
        claim_id = data.get("claim_id")
        ok = (
            bool(claim_id)
            and data.get("status") == "initial"
            and data.get("status_url") == f"/claims/{claim_id}/status"
            and data.get("results_url") == f"/claims/{claim_id}/results"
            and bool(data.get("start_url"))
        )
        record("202 + claim_id + status=initial + urls", ok, f"claim_id={claim_id}")
        if not ok:
            record("response schema", False, json.dumps(data))
        return claim_id
    except Exception as e:
        record("create claim", False, str(e))
        return None


def test_status_initial(claim_id: str) -> bool:
    print_info("5. GET /claims/{id}/status before start")
    try:
        resp = api_get(f"/claims/{claim_id}/status")
        if resp.status_code != 200:
            return record("status endpoint returns 200", False, f"HTTP {resp.status_code}")
        data = resp.json()
        ok = (
            data.get("claim_id") == claim_id
            and data.get("status") == "initial"
            and data.get("document_count") == 1
            and data.get("rule_count") == 1
            and data.get("result_available") is False
        )
        return record("claim is initial with documents stored", ok, f"status={data.get('status')}")
    except Exception as e:
        return record("status before start", False, str(e))


def test_results_not_ready(claim_id: str) -> bool:
    print_info("6. GET /claims/{id}/results before completion")
    try:
        resp = api_get(f"/claims/{claim_id}/results")
        ok = resp.status_code in (409, 200)
        if resp.status_code == 200:
            # The analysis may already be complete on a very fast mock backend.
            return record("results endpoint responds", True, "analysis already completed")
        return record("results unavailable (409)", ok, f"HTTP {resp.status_code}")
    except Exception as e:
        return record("results before completion", False, str(e))


def test_start_claim(claim_id: str) -> bool:
    print_info("7. POST /admin/claims/{id}/start")
    try:
        resp = api_post(
            f"/admin/claims/{claim_id}/start", {}, headers=admin_headers()
        )
        if resp.status_code == 401:
            return record(
                "admin start authorized",
                False,
                "HTTP 401 - set ADMIN_API_TOKEN and send it via X-Admin-Token",
            )
        if resp.status_code == 503:
            return record(
                "admin start authorized",
                False,
                "HTTP 503 - set ADMIN_API_TOKEN or ALLOW_INSECURE_ADMIN=true",
            )
        if resp.status_code != 202:
            return record(
                "admin start accepted with 202",
                False,
                f"HTTP {resp.status_code}: {resp.text[:200]}",
            )
        data = resp.json()
        ok = data.get("claim_id") == claim_id and data.get("status") == "in_progress"
        record("202 + status=in_progress", ok, f"status={data.get('status')}")

        second = api_post(
            f"/admin/claims/{claim_id}/start", {}, headers=admin_headers()
        )
        record(
            "duplicate start rejected with 409",
            second.status_code == 409,
            f"HTTP {second.status_code}",
        )
        return ok
    except Exception as e:
        return record("start claim", False, str(e))


def _verify_completed_result(data) -> tuple:
    """Verify the compact 'shap_values' result format returned by the API."""
    wrapper = data.get("result")
    if not isinstance(wrapper, dict):
        return False, "missing top-level 'result'"
    analysis = wrapper.get("result")
    if not isinstance(analysis, dict):
        return False, "missing nested result.result (analysis)"
    if "shap_analysis" not in analysis:
        return False, f"analysis missing 'shap_analysis', got keys {list(analysis.keys())}"
    rules = analysis["shap_analysis"]
    if not isinstance(rules, list) or not rules:
        return False, "'shap_analysis' is empty"
    first = rules[0]
    missing = [k for k in ("rule_id", "rule_text", "rule_status", "shap_values") if k not in first]
    if missing:
        return False, f"rule entry missing {missing}"
    sv = first["shap_values"]
    if not (isinstance(sv, list) and len(sv) > 0 and isinstance(sv[0], dict)):
        return False, f"shap_values should be [{{doc_id: value}}, ...], got {sv!r}"
    return True, f"{len(rules)} rule(s); first rule {first['rule_id']} -> {sv}"


def test_poll_and_results(claim_id: str, full: bool) -> bool:
    print_info("8. GET /claims/{id}/status + results")
    deadline = time.time() + (600 if full else 10)
    last_status = None
    try:
        while time.time() < deadline:
            resp = api_get(f"/claims/{claim_id}/status")
            if resp.status_code != 200:
                return record("status endpoint returns 200", False, f"HTTP {resp.status_code}")
            data = resp.json()
            last_status = data.get("status")

            if last_status == "completed":
                results = api_get(f"/claims/{claim_id}/results")
                if results.status_code != 200:
                    return record("results endpoint returns 200", False, f"HTTP {results.status_code}")
                ok, detail = _verify_completed_result(results.json())
                record("claim completed + results verified", ok, detail)
                return ok
            if last_status == "error":
                return record("claim finished with error", False, data.get("error"))
            time.sleep(1)

        if last_status in ("initial", "in_progress") and not full:
            print_warning(f"  (contract OK - claim still {last_status}, not waiting for full analysis)")
            return record("claim started and status endpoint responds", True, f"status={last_status}")
        return record("claim completed within timeout", False, f"still {last_status}")
    except Exception as e:
        return record("poll status", False, str(e))


def test_nonexistent_claim() -> bool:
    print_info("9. GET /claims/{nonexistent}/status")
    try:
        resp = api_get(f"/claims/{uuid.uuid4()}/status")
        ok = resp.status_code == 404
        return record("nonexistent claim returns 404", ok, f"HTTP {resp.status_code}")
    except Exception as e:
        return record("nonexistent claim", False, str(e))


def test_legacy_alias() -> bool:
    print_info("10. Legacy POST /polycontext + status")
    try:
        resp = api_post("/polycontext", SMALL_POLYCONTEXT)
        if resp.status_code != 202:
            return record("legacy submit accepted with 202", False, f"HTTP {resp.status_code}")
        data = resp.json()
        job_id = data.get("job_id")
        ok = bool(job_id) and data.get("status") == "initial" and bool(data.get("start_url"))
        record("legacy 202 + job_id + status=initial", ok, f"job_id={job_id}")

        status = api_get(f"/polycontext/{job_id}")
        status_ok = status.status_code == 200 and status.json().get("job_id") == job_id
        record("legacy status endpoint responds", status_ok, f"HTTP {status.status_code}")
        return ok and status_ok
    except Exception as e:
        return record("legacy alias", False, str(e))


def main():
    global API_BASE_URL
    parser = argparse.ArgumentParser(description="Test Explainability Monitor API endpoints")
    parser.add_argument("--full", action="store_true",
                        help="Wait for a real SHAP analysis to complete (default: API contract only)")
    parser.add_argument("--base-url", default="http://localhost:8000", help="API base URL (default: %(default)s)")
    args = parser.parse_args()
    API_BASE_URL = args.base_url.rstrip("/")

    print(f"\n{BLUE}{'='*60}")
    print(f"EXPLAINABILITY MONITOR API TESTS  ({'full' if args.full else 'quick'} mode)")
    print(f"{'='*60}{RESET}\n")

    if not test_health():
        print_error("\nServer not reachable - start it with: python3 main.py")
        sys.exit(1)

    test_validation_empty()
    test_validation_non_object()

    claim_id = test_create_claim()
    if claim_id:
        test_status_initial(claim_id)
        test_results_not_ready(claim_id)
        if test_start_claim(claim_id):
            test_poll_and_results(claim_id, full=args.full)

    test_nonexistent_claim()
    test_legacy_alias()

    print(f"\n{BLUE}{'='*60}")
    total = PASSED + len(FAILURES)
    print(f"SUMMARY: {PASSED}/{total} passed")
    print(f"{'='*60}{RESET}")
    if FAILURES:
        print_error("Failed tests: " + ", ".join(FAILURES))
        sys.exit(1)
    print_success("All tests passed!")


if __name__ == "__main__":
    main()
