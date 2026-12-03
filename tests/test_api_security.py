"""Security tests for SSRF host restrictions and BYOK API key hygiene."""

from __future__ import annotations

import io
import json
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
        "https://127.0.0.1/owner/repo",
        "https://localhost/owner/repo",
        "https://evil.com/owner/repo",
        "https://evil-github.com/owner/repo",
        "https://github.com.evil.com/owner/repo",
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

    lookalike_req = urllib.request.Request("https://evil-github.com/owner/repo")
    with pytest.raises(urllib.error.URLError):
        _safe_github_urlopen(lookalike_req, timeout=1.0)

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
    with pytest.raises(urllib.error.URLError):
        handler.redirect_request(
            urllib.request.Request("https://github.com/a/b"),
            None,
            302,
            "Found",
            {},
            "https://evil-github.com/a/b",
        )


def test_load_github_project_quotes_raw_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_urls: list[str] = []

    class _Resp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self, _n: int = -1) -> bytes:
            return self._payload

    def _fake_safe_urlopen(req: urllib.request.Request, *, timeout: float) -> _Resp:
        requested_urls.append(req.full_url)
        if "api.github.com/repos/" in req.full_url:
            return _Resp(
                json.dumps(
                    {
                        "tree": [
                            {"type": "blob", "path": "src/my file#1?.py", "size": 20},
                        ]
                    }
                ).encode("utf-8")
            )
        return _Resp(b"def ok():\n    return 1\n")

    monkeypatch.setattr("foresight.api._safe_github_urlopen", _fake_safe_urlopen)
    client = TestClient(create_app())
    resp = client.post(
        "/api/load-github-project",
        json={"url": "https://github.com/octocat/hello-world"},
    )
    assert resp.status_code == 200
    assert any(
        u == "https://raw.githubusercontent.com/octocat/hello-world/HEAD/src/my%20file%231%3F.py"
        for u in requested_urls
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


@pytest.mark.parametrize(
    "bad_key",
    [
        "sk-header-inject-123\r\nX-Injected: evil",
        "sk-newline-inject-456\nAuthorization: Bearer evil",
        "sk-null-byte-789\x00extra",
        "sk-del-char-000\x7fextra",
    ],
)
def test_generate_branches_rejects_control_chars_in_api_key(
    bad_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def _fail_urlopen(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("urlopen must not be called for invalid api_key")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    client = TestClient(create_app())
    resp = client.post(
        "/api/generate-branches",
        json={
            "provider": "openai",
            "api_key": bad_key,
            "issue_description": "Fix bug",
            "repo_files": {"a.py": "x = 1\n"},
        },
    )
    assert resp.status_code == 422
    assert not called
    assert "sk-" not in resp.text
    assert bad_key not in resp.text


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda url, key: urllib.error.HTTPError(
            url, 401, f"Unauthorized key={key}", {}, io.BytesIO(key.encode("utf-8"))
        ),
        lambda _url, key: urllib.error.URLError(f"Connection failed with key {key}"),
        lambda _url, key: ValueError(f"Invalid header value for key {key}"),
    ],
)
def test_generate_branches_redacts_api_key_on_upstream_errors(
    exc_factory: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_key = "sk-upstream-error-secret-98765"

    def _raise_err(req: urllib.request.Request, timeout: float = 12.0) -> object:
        raise exc_factory(req.full_url, secret_key)  # type: ignore[operator]

    monkeypatch.setattr(urllib.request, "urlopen", _raise_err)
    client = TestClient(create_app())
    resp = client.post(
        "/api/generate-branches",
        json={
            "provider": "openai",
            "api_key": secret_key,
            "issue_description": "Fix bug",
            "repo_files": {"a.py": "x = 1\n"},
        },
    )
    assert resp.status_code == 422
    assert secret_key not in resp.text
