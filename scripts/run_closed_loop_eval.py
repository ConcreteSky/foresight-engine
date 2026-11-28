"""Closed-Loop SWE-bench Lite Docker Evaluation: Unsteered Agent vs. ForesightAgentWrapper.

Runs 10-15 held-out SWE-bench Lite issues in isolated Docker containers (local Docker or
GitHub Codespaces — NEVER run Docker inside Google Colab) at identical token budgets,
comparing:
1. Unsteered Agent (baseline LLM edit-test loop)
2. Foresight-Steered Agent (`ForesightAgentWrapper` with trained PRM + import-qualified AST
   + non-polluting git tree rollback)

Strict honesty contract: requires real Docker + a real LLM API key (`OPENAI_API_KEY`,
`GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`). Never fabricates or mocks
closed-loop results.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.agent_adapter import ExecutionOutcome, ForesightAgentWrapper, ProposedEdit  # noqa: E402
from foresight.config import BacktrackConfig, GatingConfig  # noqa: E402
from foresight.pure_prm import PurePythonPRMEnsemble  # noqa: E402


def _check_docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def _resolve_llm_credentials(provider: str) -> tuple[str, str]:
    env_map = {
        "openai": ("OPENAI_API_KEY", "gpt-4o-mini"),
        "gemini": ("GEMINI_API_KEY", "gemini-2.0-flash"),
        "groq": ("GROQ_API_KEY", "llama-3.3-70b-versatile"),
        "openrouter": ("OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
    }
    env_var, default_model = env_map[provider]
    key = os.environ.get(env_var, "").strip()
    return key, default_model


def _propose_llm_edit(
    *,
    provider: str,
    api_key: str,
    model: str,
    issue_text: str,
    feedback: str,
    repo_files_preview: str,
) -> tuple[str, float]:
    """Request one real unified diff from the configured LLM provider via stdlib urllib."""
    sys_msg = (
        "You are an autonomous Python SWE agent. Output ONLY a valid git unified diff "
        "(diff --git a/... b/...) that fixes the issue cleanly. No markdown prose."
    )
    user_msg = (
        f"ISSUE:\n{issue_text[:2500]}\n\n"
        f"FEEDBACK / TEST OUTPUT:\n{feedback[:1500]}\n\n"
        f"RELEVANT FILES:\n{repo_files_preview[:6000]}"
    )
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": sys_msg}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {"temperature": 0.2},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
    else:
        ep = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }[provider]
        body = json.dumps(
            {
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            ep,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )

    with urllib.request.urlopen(req, timeout=30.0) as resp:
        data = json.loads(resp.read(512 * 1024).decode("utf-8", errors="ignore"))

    if provider == "gemini":
        text = str(data["candidates"][0]["content"]["parts"][0]["text"])
        usage = data.get("usageMetadata", {})
        toks = float(usage.get("totalTokenCount") or max(400, (len(user_msg) + len(text)) // 4))
    else:
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        toks = float(usage.get("total_tokens") or max(400, (len(user_msg) + len(text)) // 4))
    return text.strip(), toks


def _run_docker_pytest(repo_dir: Path, docker_image: str, test_cmd: str) -> ExecutionOutcome:
    """Execute repository test suite inside an isolated Docker container."""
    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{repo_dir}:/workspace",
            "-w",
            "/workspace",
            docker_image,
            "bash",
            "-lc",
            test_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    out = proc.stdout + "\n" + proc.stderr
    passed = 1 if proc.returncode == 0 else 0
    failed = 0 if proc.returncode == 0 else 1
    return ExecutionOutcome(
        exit_code=proc.returncode,
        tests_passed=passed,
        tests_failed=failed,
        stdout=proc.stdout[-2000:],
        stderr=(proc.stderr or out)[-2000:],
    )


def run_closed_loop_eval(
    *,
    num_issues: int,
    provider: str,
    model: str | None,
    docker_image: str,
    token_budget: float,
    max_steps: int,
    weights_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    if not _check_docker_available():
        raise RuntimeError(
            "Docker daemon is not available in this environment. "
            "Run scripts/run_closed_loop_eval.py on a host with Docker Desktop or GitHub Codespaces."
        )
    api_key, default_model = _resolve_llm_credentials(provider)
    if not api_key:
        raise RuntimeError(
            f"Missing API key environment variable for provider '{provider}'. "
            "Export the API key before running closed-loop evaluation."
        )
    chosen_model = model or default_model

    from datasets import load_dataset

    from foresight.api import _apply_unified_diff_to_files

    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    issues = [dict(ds[i]) for i in range(min(num_issues, len(ds)))]
    bundle = PurePythonPRMEnsemble.load_bundle(weights_path)

    results: list[dict[str, Any]] = []
    for item in issues:
        instance_id = str(item["instance_id"])
        repo = str(item["repo"])
        base_commit = str(item["base_commit"])
        problem = str(item.get("problem_statement", ""))

        with tempfile.TemporaryDirectory(prefix=f"foresight_cl_{instance_id}_") as tmp_dir:
            base_repo = Path(tmp_dir) / "repo"
            subprocess.run(
                ["git", "clone", "--filter=blob:none", f"https://github.com/{repo}.git", str(base_repo)],
                capture_output=True,
                check=True,
            )
            subprocess.run(["git", "checkout", base_commit], cwd=base_repo, capture_output=True, check=True)

            # Evaluate both Unsteered and Foresight-Steered on identical clean copies
            per_policy: dict[str, Any] = {}
            for policy in ("unsteered", "foresight_steered"):
                work_repo = Path(tmp_dir) / f"work_{policy}"
                shutil.copytree(base_repo, work_repo)
                wrapper = (
                    ForesightAgentWrapper(
                        work_repo,
                        issue_text=problem,
                        pre_model=bundle["pre"],
                        post_model=bundle["post"],
                        gating_cfg=GatingConfig(),
                        backtrack_cfg=BacktrackConfig(),
                        token_budget=token_budget,
                    )
                    if policy == "foresight_steered"
                    else None
                )
                tokens_used = 0.0
                vetoes = 0
                backtracks = 0
                passed = False
                feedback = "Initial attempt."
                test_cmd = "pytest -q"

                for step_idx in range(1, max_steps + 1):
                    if tokens_used >= token_budget:
                        break
                    py_map = {
                        str(p.relative_to(work_repo)).replace("\\", "/"): p.read_text(
                            encoding="utf-8", errors="ignore"
                        )
                        for p in sorted(work_repo.rglob("*.py"))[:15]
                    }
                    preview = "\n".join(f"### {k}\n{v[:800]}" for k, v in py_map.items())
                    diff_text, step_toks = _propose_llm_edit(
                        provider=provider,
                        api_key=api_key,
                        model=chosen_model,
                        issue_text=problem,
                        feedback=feedback,
                        repo_files_preview=preview,
                    )
                    tokens_used += step_toks
                    updates = _apply_unified_diff_to_files(py_map, diff_text)
                    if not updates:
                        feedback = "Previous diff was empty or could not be parsed. Output valid unified diff."
                        continue

                    if wrapper is not None:
                        edit = ProposedEdit(
                            step_idx=step_idx,
                            action_summary=f"LLM step {step_idx}",
                            unified_diff=diff_text,
                            file_updates=updates,
                            tokens_spent=step_toks,
                        )
                        res = wrapper.step(
                            edit, lambda d: _run_docker_pytest(d, docker_image, test_cmd)
                        )
                        if res.decision == "VETO":
                            vetoes += 1
                            feedback = res.feedback_message or "Edit vetoed by Foresight."
                            continue
                        if res.decision == "BACKTRACKED":
                            backtracks += 1
                            feedback = res.feedback_message or "Backtracked after regression."
                            continue
                        if res.execution and res.execution.exit_code == 0:
                            passed = True
                            break
                        feedback = (res.execution.stderr if res.execution else "") or "Tests failed."
                    else:
                        for rel, content in updates.items():
                            p = work_repo / rel
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_text(content, encoding="utf-8")
                        out = _run_docker_pytest(work_repo, docker_image, test_cmd)
                        if out.exit_code == 0:
                            passed = True
                            break
                        feedback = out.stderr or "Tests failed."

                per_policy[policy] = {
                    "passed": passed,
                    "tokens_used": round(tokens_used, 1),
                    "vetoes": vetoes,
                    "backtracks": backtracks,
                }
            results.append({"instance_id": instance_id, "repo": repo, **per_policy})

    payload = {
        "status": "completed_docker_closed_loop",
        "provider": provider,
        "model": chosen_model,
        "docker_image": docker_image,
        "token_budget": token_budget,
        "num_issues": len(results),
        "unsteered_pass_rate": round(
            sum(1 for r in results if r["unsteered"]["passed"]) / max(1, len(results)), 4
        ),
        "foresight_pass_rate": round(
            sum(1 for r in results if r["foresight_steered"]["passed"]) / max(1, len(results)), 4
        ),
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-loop SWE-bench Lite Docker evaluation.")
    parser.add_argument("--num-issues", type=int, default=12)
    parser.add_argument("--provider", choices=["openai", "gemini", "groq", "openrouter"], default="openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--docker-image", default="python:3.11-slim")
    parser.add_argument("--token-budget", type=float, default=40000.0)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--weights", default="artifacts/prm_weights.json")
    parser.add_argument("--out", default="artifacts/exp0b_closed_loop.json")
    args = parser.parse_args()

    try:
        payload = run_closed_loop_eval(
            num_issues=args.num_issues,
            provider=args.provider,
            model=args.model,
            docker_image=args.docker_image,
            token_budget=args.token_budget,
            max_steps=args.max_steps,
            weights_path=Path(args.weights),
            out_path=Path(args.out),
        )
    except RuntimeError as exc:
        print(f"Blocked: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
