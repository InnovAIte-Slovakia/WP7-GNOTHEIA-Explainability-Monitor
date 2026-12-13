# 

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IP_PATTERN = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
ALLOWED_IPS = {"0.0.0.0", "127.0.0.1"}

# Internal host patterns are environment-specific and must not be committed.
# Provide a comma-separated regex list in INTERNAL_HOST_PATTERNS (for example
# in CI) so the scan can detect leaked internal names without storing them.
_INTERNAL_PATTERNS = [
    pattern.strip()
    for pattern in os.environ.get("INTERNAL_HOST_PATTERNS", "").split(",")
    if pattern.strip()
]
INTERNAL_HOST = (
    re.compile("|".join(_INTERNAL_PATTERNS), re.IGNORECASE)
    if _INTERNAL_PATTERNS
    else None
)


_SKIP_DIRS = {
    ".git", ".kilo", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".pip-cache", "output", "shap_results", "shap_results_batch", "node_modules",
}


def _tracked_files():
    """Tracked files via git; filesystem walk when git is unavailable (CI slim image)."""
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return [ROOT / line for line in out.stdout.splitlines() if line]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return [
            path
            for path in ROOT.rglob("*")
            if path.is_file() and not (set(path.relative_to(ROOT).parts) & _SKIP_DIRS)
        ]


def test_no_internal_hosts_in_tracked_files():
    offenders = []
    for path in _tracked_files():
        if path.suffix.lower() in {".png", ".jpg", ".svg", ".drawio", ".zip", ".pyc"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        bad_ips = [ip for ip in IP_PATTERN.findall(text) if ip not in ALLOWED_IPS]
        if bad_ips or (INTERNAL_HOST and INTERNAL_HOST.search(text)):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, f"internal hosts found in: {offenders}"


def test_release_artefacts_present():
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    assert "shap==" in lock.lower() and len(lock.splitlines()) > 10

    sbom = json.loads((ROOT / "docs" / "sbom.cdx.json").read_text(encoding="utf-8"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.5"
    assert len(sbom["components"]) >= 15


def test_gateway_url_from_environment():
    env = dict(os.environ)
    env["MISTRAL_API_BASE_URL"] = "https://gateway.example.test/v1"
    code = (
        "import sys; sys.path.insert(0, '.');"
        "import shap_matrix_analysis as s;"
        "print(s.API_BASE_URL)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "https://gateway.example.test/v1"


def test_licence_declarations_are_consistent():
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in licence and "Version 2.0, January 2004" in licence

    for doc in ("README.md", "docs/reference.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "pending IP agreement" not in text, f"{doc} still says the licence is pending"
        assert "Apache License 2.0" in text, f"{doc} does not state the licence"

    sbom = json.loads((ROOT / "docs" / "sbom.cdx.json").read_text(encoding="utf-8"))
    declared = sbom["metadata"]["component"].get("licenses")
    assert declared and declared[0]["license"].get("id") == "Apache-2.0"


def test_third_party_notices_cover_requirements():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").lower()
    notices = notices.replace("_", "-")
    missing = []
    for req_file in ("requirements.txt", "requirements-dev.txt", "requirements-optional.txt"):
        for raw in (ROOT / req_file).read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            name = re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower().replace("_", "-")
            if name not in notices:
                missing.append(f"{name} ({req_file})")
    assert not missing, f"not listed in THIRD_PARTY_NOTICES.md: {missing}"
