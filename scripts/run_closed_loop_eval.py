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
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from foresight.agent_adapter import ExecutionOutcome, ForesightAgentWrapper, ProposedEdit  # noqa: E402
from foresight.config import BacktrackConfig, GatingConfig  # noqa: E402
from foresight.pure_prm import PurePythonPRMEnsemble  # noqa: E402

_PROVIDER_ENV_MAP: dict[str, tuple[str, str]] = {
    "openai": ("OPENAI_API_KEY", "gpt-4o-mini"),
    "gemini": ("GEMINI_API_KEY", "gemini-2.0-flash"),
    "groq": ("GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": ("OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
}


def _check_docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _resolve_llm_credentials(provider: str) -> tuple[str, str]:
    env_var, default_model = _PROVIDER_ENV_MAP[provider]
    key = os.environ.get(env_var, "").strip()
    return key, default_model


def _parse_seeds(raw_seeds: list[str] | str) -> list[int]:
    tokens = [raw_seeds] if isinstance(raw_seeds, str) else list(raw_seeds)
    seeds: list[int] = []
    for tok in tokens:
        for part in tok.split(","):
            s = part.strip()
            if not s:
                continue
            try:
                seeds.append(int(s))
            except ValueError as exc:
                raise RuntimeError(f"Invalid seed value '{s}'; expected integers.") from exc
    if not seeds:
        raise RuntimeError("At least one integer seed is required via --seeds.")
    return seeds


def _propose_llm_edit(
    *,
    provider: str,
    api_key: str,
    model: str,
    issue_text: str,
    feedback: str,
    repo_files_preview: str,
    seed: int | None = None,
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
        req_payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        if seed is not None and provider in {"openai", "groq"}:
            req_payload["seed"] = seed
        body = json.dumps(req_payload).encode("utf-8")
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


_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def _rank_relevant_py_files(
    work_repo: Path, problem_statement: str, top_k: int = 10
) -> tuple[str, dict[str, str]]:
    """BM25/TF-IDF lexical ranking against problem_statement -> (directory_tree, top_k {rel: code})."""
    skip = {".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist"}
    all_py = [
        p
        for p in sorted(work_repo.rglob("*.py"))
        if not any(part in skip for part in p.parts)
    ]
    rel_paths = [str(p.relative_to(work_repo)).replace("\\", "/") for p in all_py]
    tree_summary = "\n".join(rel_paths[:120])

    query_toks = [t.lower() for t in _TOK_RE.findall(problem_statement)]
    query_counts = Counter(query_toks)
    docs: list[tuple[str, str, Counter[str], int]] = []
    df: Counter[str] = Counter()

    for p, rel in zip(all_py, rel_paths):
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        toks = [t.lower() for t in _TOK_RE.findall(rel + " " + text[:4000])]
        c = Counter(toks)
        for k in c:
            df[k] += 1
        docs.append((rel, text, c, len(toks)))

    n_docs = max(1, len(docs))
    avgdl = sum(d[3] for d in docs) / float(n_docs) or 1.0
    k1, b = 1.5, 0.75

    scored: list[tuple[float, str, str]] = []
    for rel, text, c, dl in docs:
        score = 0.0
        for q, _ in query_counts.items():
            tf = c.get(q, 0)
            if tf == 0:
                continue
            idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        # Bonus if filename or stem appears directly in problem statement
        if Path(rel).stem.lower() in problem_statement.lower():
            score += 3.0
        scored.append((score, rel, text))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top_map = {rel: text for _, rel, text in scored[:top_k]}
    return tree_summary, top_map


def _prepare_docker_image_for_repo(
    base_repo: Path,
    *,
    instance_id: str,
    base_image: str,
    use_swebench_images: bool,
) -> tuple[str, str]:
    """Return (docker_image, test_cmd) with pytest + repo dependencies installed and verified."""
    if use_swebench_images:
        sb_img = f"swebench/sweb.eval.x86_64.{instance_id.lower()}:latest"
        return sb_img, "pytest -q"

    tag = f"foresight-eval-{re.sub(r'[^a-z0-9_-]+', '-', instance_id.lower())[:48]}"
    dockerfile = (
        f"FROM {base_image}\n"
        "WORKDIR /workspace\n"
        "COPY . /workspace\n"
        "RUN pip install --no-cache-dir -q pytest && "
        "(pip install --no-cache-dir -q --no-build-isolation -e . || true)\n"
    )
    df_path = base_repo / ".Dockerfile.foresight"
    df_path.write_text(dockerfile, encoding="utf-8")
    try:
        build = subprocess.run(
            ["docker", "build", "-q", "-f", str(df_path), "-t", tag, str(base_repo)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(f"Docker setup build failed for {instance_id}: {build.stderr[-400:]}")
    finally:
        if df_path.exists():
            df_path.unlink()

    # Verify pytest actually executes inside the container (exit_code != 127)
    probe = _run_docker_pytest(base_repo, tag, "pytest --version")
    if probe.exit_code == 127:
        raise RuntimeError(f"pytest not executable inside Docker image {tag} (exit_code=127).")
    return tag, "pytest -q"


def run_dry_run(
    *,
    provider: str,
    model: str | None,
    weights_path: Path,
    seeds: list[int],
) -> dict[str, Any]:
    """Validate PRM weights, GatingConfig thresholds, Docker, and API key without running eval."""
    if not weights_path.exists():
        raise RuntimeError(f"PRM weights file not found: {weights_path}")
    bundle = PurePythonPRMEnsemble.load_bundle(weights_path)
    if "pre" not in bundle or "post" not in bundle:
        raise RuntimeError(
            f"PRM weights bundle at {weights_path} is missing required 'pre'/'post' models."
        )

    gating_cfg = GatingConfig()
    docker_ok = _check_docker_available()
    env_var, default_model = _PROVIDER_ENV_MAP[provider]
    api_key, _ = _resolve_llm_credentials(provider)
    api_key_ok = bool(api_key)

    return {
        "status": "dry_run_ok",
        "weights_path": str(weights_path),
        "weights_loaded": sorted(bundle.keys()),
        "gating_config": {
            "delta_veto": gating_cfg.delta_veto,
            "sigma_fork": gating_cfg.sigma_fork,
        },
        "provider": provider,
        "model": model or default_model,
        "seeds": seeds,
        "checks": {
            "docker_available": docker_ok,
            "docker_message": (
                "Docker daemon is reachable."
                if docker_ok
                else "Docker daemon is NOT available (install/start Docker Desktop or use GitHub Codespaces)."
            ),
            "api_key_env": env_var,
            "api_key_present": api_key_ok,
            "api_key_message": (
                f"{env_var} is set."
                if api_key_ok
                else f"{env_var} is NOT set (export {env_var} before running live closed-loop evaluation)."
            ),
        },
    }


def run_closed_loop_eval(
    *,
    num_issues: int,
    provider: str,
    model: str | None,
    docker_image: str,
    use_swebench_images: bool,
    token_budget: float,
    max_steps: int,
    weights_path: Path,
    out_path: Path,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    if not _check_docker_available():
        raise RuntimeError(
            "Docker daemon is not available in this environment. "
            "Run scripts/run_closed_loop_eval.py on a host with Docker Desktop or GitHub Codespaces."
        )
    api_key, default_model = _resolve_llm_credentials(provider)
    if not api_key:
        env_var, _ = _PROVIDER_ENV_MAP[provider]
        raise RuntimeError(
            f"Missing API key environment variable '{env_var}' for provider '{provider}'. "
            "Export the API key before running closed-loop evaluation."
        )
    chosen_model = model or default_model
    active_seeds = seeds or [42, 43, 44]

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
            eval_image, test_cmd = _prepare_docker_image_for_repo(
                base_repo,
                instance_id=instance_id,
                base_image=docker_image,
                use_swebench_images=use_swebench_images,
            )

            # Evaluate both Unsteered and Foresight-Steered on identical clean copies per seed
            for seed in active_seeds:
                per_policy: dict[str, Any] = {}
                for policy in ("unsteered", "foresight_steered"):
                    work_repo = Path(tmp_dir) / f"work_{policy}_seed_{seed}"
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

                    for step_idx in range(1, max_steps + 1):
                        if tokens_used >= token_budget:
                            break
                        tree_str, py_map = _rank_relevant_py_files(work_repo, problem, top_k=10)
                        preview = (
                            f"### REPO TREE:\n{tree_str}\n\n"
                            + "\n".join(f"### {k}\n{v[:1000]}" for k, v in py_map.items())
                        )
                        diff_text, step_toks = _propose_llm_edit(
                            provider=provider,
                            api_key=api_key,
                            model=chosen_model,
                            issue_text=problem,
                            feedback=feedback,
                            repo_files_preview=preview,
                            seed=seed + step_idx,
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
                                edit, lambda d: _run_docker_pytest(d, eval_image, test_cmd)
                            )
                            if res.decision == "VETO":
                                vetoes += 1
                                feedback = res.feedback_message or "Edit vetoed by Foresight."
                                continue
                            if res.decision == "FORK_REQUIRED":
                                feedback = res.feedback_message or "Fork required by Foresight."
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
                            out = _run_docker_pytest(work_repo, eval_image, test_cmd)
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
                results.append({"instance_id": instance_id, "repo": repo, "seed": seed, **per_policy})

    payload = {
        "status": "completed_docker_closed_loop",
        "provider": provider,
        "model": chosen_model,
        "docker_image": docker_image,
        "token_budget": token_budget,
        "seeds": active_seeds,
        "num_issues": len(issues),
        "num_trials": len(results),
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
    parser.add_argument(
        "--use-swebench-images",
        action="store_true",
        help="Use official per-instance SWE-bench Docker images instead of building per-repo setup image.",
    )
    parser.add_argument("--token-budget", type=float, default=40000.0)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=["42,43,44"],
        help="Comma- or space-separated random seeds per issue (default: 42,43,44).",
    )
    parser.add_argument("--weights", default="artifacts/prm_weights.json")
    parser.add_argument("--out", default="artifacts/exp0b_closed_loop.json")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate PRM weights, GatingConfig thresholds, Docker, and API key without running eval.",
    )
    args = parser.parse_args()

    try:
        seeds = _parse_seeds(args.seeds)
        if args.dry_run:
            report = run_dry_run(
                provider=args.provider,
                model=args.model,
                weights_path=Path(args.weights),
                seeds=seeds,
            )
            print(json.dumps(report, indent=2))
            return 0

        payload = run_closed_loop_eval(
            num_issues=args.num_issues,
            provider=args.provider,
            model=args.model,
            docker_image=args.docker_image,
            use_swebench_images=args.use_swebench_images,
            token_budget=args.token_budget,
            max_steps=args.max_steps,
            weights_path=Path(args.weights),
            out_path=Path(args.out),
            seeds=seeds,
        )
    except RuntimeError as exc:
        print(f"Blocked: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
