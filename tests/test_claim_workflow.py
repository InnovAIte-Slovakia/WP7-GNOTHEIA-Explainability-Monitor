"""Claim workflow tests (models, reconstruction and validation).


"""
import json

import pytest

from db import ClaimDocument, ClaimJob, STATUS_INITIAL
from main import build_polycontext_from_claim, validate_claim_submission
from exceptions import PolycontextValidationError


def _valid_payload():
    return {
        "id": "PC-1",
        "claim": {"claimId": "CLM-1", "claimant": "Alice"},
        "policy": {"policyId": "POL-1", "product": "PBI"},
        "contextDocuments": [
            {
                "extractedDocumentId": "DOC-1",
                "extractedDocumentContent": "Claim report",
                "documentType": "claim_report",
                "channel": "Email",
                "customField": "kept",
            }
        ],
        "rules": [
            {"id": "R1", "rule": "Rule text", "status": "PASSED"},
        ],
    }


def test_validate_accepts_valid_payload():
    validate_claim_submission(_valid_payload())


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda p: p.pop("claim"), "'claim'"),
        (lambda p: p.pop("contextDocuments"), "'contextDocuments'"),
        (lambda p: p.update(contextDocuments=[]), "'contextDocuments'"),
        (lambda p: p.pop("rules"), "'rules'"),
        (lambda p: p["rules"][0].update(status="MAYBE"), "status"),
        (
            lambda p: p["contextDocuments"][0].update(
                extractedDocumentContent=""
            ),
            "extractedDocumentContent",
        ),
    ],
)
def test_validate_rejects_invalid_payload(mutate, fragment):
    payload = _valid_payload()
    mutate(payload)
    with pytest.raises(PolycontextValidationError) as exc:
        validate_claim_submission(payload)
    assert fragment in exc.value.detail


def test_validate_rejects_duplicate_document_ids():
    payload = _valid_payload()
    payload["contextDocuments"].append(
        dict(payload["contextDocuments"][0])
    )
    with pytest.raises(PolycontextValidationError) as exc:
        validate_claim_submission(payload)
    assert "Duplicate" in exc.value.detail


def test_build_polycontext_from_claim_round_trip():
    payload = _valid_payload()
    claim_context = {
        key: value for key, value in payload.items() if key != "contextDocuments"
    }
    job = ClaimJob(
        id="job-1",
        external_claim_id="CLM-1",
        status=STATUS_INITIAL,
        claim_context=json.dumps(claim_context),
        rules=json.dumps(payload["rules"]),
    )
    job.documents = [
        ClaimDocument(
            id="doc-row-1",
            claim_id="job-1",
            document_id="DOC-1",
            document_type="claim_report",
            channel="Email",
            content="Claim report",
            document_metadata=json.dumps(payload["contextDocuments"][0]),
            position=0,
        )
    ]

    polycontext = build_polycontext_from_claim(job)

    assert polycontext["id"] == "PC-1"
    assert polycontext["claim"]["claimId"] == "CLM-1"
    assert polycontext["policy"]["policyId"] == "POL-1"
    assert polycontext["rules"][0]["id"] == "R1"
    assert polycontext["contextDocuments"][0]["extractedDocumentId"] == "DOC-1"
    assert polycontext["contextDocuments"][0]["customField"] == "kept"


def test_build_polycontext_falls_back_to_job_id():
    job = ClaimJob(
        id="job-2",
        external_claim_id=None,
        status=STATUS_INITIAL,
        claim_context=json.dumps({"claim": {"claimId": "CLM-2"}}),
        rules=json.dumps([]),
    )
    job.documents = []
    polycontext = build_polycontext_from_claim(job)
    assert polycontext["id"] == "job-2"
    assert polycontext["contextDocuments"] == []
    assert polycontext["rules"] == []
