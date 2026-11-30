"""Security tests for SSRF host restrictions and BYOK API key hygiene."""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient

from foresight.api import (
    _ALLOWED_GITHUB_HOSTS,
    _safe_github_urlopen,
    _SafeHostRedirectHandler,
    create_app,
)


def test_github_endpoints_reject_ssrf_urls() -> None:
    client = TestClient(create_app())
    bad_urls = [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/api/health",
        "https://evil.com/owner/repo",
        "https://github.com@evil.com/owner/repo",
        "https://github.com/../etc/pull/1",
        "https://github.com/owner/..",
        "file:///etc/passwd",
    ]
    for url in bad_urls:
        r1 = client.post("/api/load-github-project", json={"url": url})
        assert r1.status_code == 422, f"Expected 422 for {url}, got {r1.status_code}"
        r2 = client.post("/api/fetch-pr-diff", json={"pr_url": url})
        assert r2.status_code == 422, f"Expected 422 for {url}, got {r2.status_code}"


def test_safe_github_urlopen_blocks_disallowed_hosts_and_redirects() -> None:
    req = urllib.request.Request("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(urllib.error.URLError):
        _safe_github_urlopen(req, timeout=1.0)

    handler = _SafeHostRedirectHandler(_ALLOWED_GITHUB_HOSTS)
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(
            urllib.request.Request("https://github.com/a/b"),
            None,
            302,
            "Found",
            {},
            "http://169.254.169.254/latest/meta-data/",
        )
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(
            urllib.request.Request("https://github.com/a/b"),
            None,
            302,
            "Found",
            {},
            "https://evil.example.com/steal",
        )


def test_generate_branches_rejects_path_traversal_model_and_never_echoes_key() -> None:
    client = TestClient(create_app())
    secret_key = "sk-test-secret-do-not-echo-99999"
    resp = client.post(
        "/api/generate-branches",
        json={
            "provider": "gemini",
            "api_key": secret_key,
            "model": "../../evil?key=leak",
            "issue_description": "Fix bug",
            "repo_files": {"a.py": "x = 1\n"},
        },
    )
    assert resp.status_code == 422
    assert secret_key not in resp.text
