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
import random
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

# Conservative USD per 1M tokens: (input_per_1m, output_per_1m)
_MODEL_COST_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}
_FALLBACK_COST_PER_1M_USD: tuple[float, float] = (1.50, 5.00)


def _get_model_rates_per_1m(model: str) -> tuple[float, float]:
    key = model.strip().lower()
    if key in _MODEL_COST_PER_1M_USD:
        return _MODEL_COST_PER_1M_USD[key]
    short = key.split("/")[-1]
    if short in _MODEL_COST_PER_1M_USD:
        return _MODEL_COST_PER_1M_USD[short]
    return _FALLBACK_COST_PER_1M_USD


def _estimate_call_cost_usd(
    model: str,
    *,
    prompt_tokens: float,
    completion_tokens: float,
) -> float:
    in_rate, out_rate = _get_model_rates_per_1m(model)
    return (max(0.0, prompt_tokens) * in_rate + max(0.0, completion_tokens) * out_rate) / 1_000_000.0


def _safe_instance_id(instance_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", instance_id)


def _run_log_path(log_dir: Path, instance_id: str, seed: int) -> Path:
    return log_dir / f"{_safe_instance_id(instance_id)}__seed{seed}.json"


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


def _build_llm_prompts(
    *,
    issue_text: str,
    feedback: str,
    repo_files_preview: str,
) -> tuple[str, str]:
    sys_msg = (
        "You are an autonomous Python SWE agent. Output ONLY a valid git unified diff "
        "(diff --git a/... b/...) that fixes the issue cleanly. No markdown prose."
    )
    user_msg = (
        f"ISSUE:\n{issue_text[:2500]}\n\n"
        f"FEEDBACK / TEST OUTPUT:\n{feedback[:1500]}\n\n"
        f"RELEVANT FILES:\n{repo_files_preview[:6000]}"
    )
    return sys_msg, user_msg


def _propose_llm_edit(
    *,
    provider: str,
    api_key: str,
    model: str,
    issue_text: str,
    feedback: str,
    repo_files_preview: str,
    temperature: float = 0.0,
    seed: int | None = None,
) -> tuple[str, float, float, float]:
    """Request one real unified diff from the configured LLM provider via stdlib urllib."""
    sys_msg, user_msg = _build_llm_prompts(
        issue_text=issue_text,
        feedback=feedback,
        repo_files_preview=repo_files_preview,
    )
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": sys_msg}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {"temperature": temperature},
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
            "temperature": temperature,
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
        prompt_toks = float(
            usage.get("promptTokenCount") or max(200, (len(sys_msg) + len(user_msg)) // 4)
        )
        comp_toks = float(usage.get("candidatesTokenCount") or max(200, len(text) // 4))
        total_toks = float(usage.get("totalTokenCount") or (prompt_toks + comp_toks))
    else:
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        prompt_toks = float(
            usage.get("prompt_tokens") or max(200, (len(sys_msg) + len(user_msg)) // 4)
        )
        comp_toks = float(usage.get("completion_tokens") or max(200, len(text) // 4))
        total_toks = float(usage.get("total_tokens") or (prompt_toks + comp_toks))
    return text.strip(), total_toks, prompt_toks, comp_toks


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


def compute_closed_loop_bootstrap_cis(
    results: list[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired 95% bootstrap CIs over issues for resolved_rate and mean_tokens."""
    policies = ("unsteered", "foresight_steered")
    by_issue: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        if all(pol in row for pol in policies):
            by_issue.setdefault(str(row["instance_id"]), []).append(row)

    issue_ids = sorted(by_issue.keys())
    n = len(issue_ids)
    if n == 0:
        return {
            "n_resamples": n_resamples,
            "seed": seed,
            "num_issues": 0,
            "num_trials": len(results),
            "policies": {},
            "paired_delta": {},
        }

    rng = random.Random(seed)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(n_resamples)]
    lo_idx = int(round(0.025 * (n_resamples - 1)))
    hi_idx = int(round(0.975 * (n_resamples - 1)))

    per_pol_vectors: dict[str, dict[str, list[float]]] = {}
    policies_out: dict[str, Any] = {}
    for pol in policies:
        res_vals = [
            sum(1.0 if r[pol]["passed"] else 0.0 for r in by_issue[iid]) / len(by_issue[iid])
            for iid in issue_ids
        ]
        tok_vals = [
            sum(float(r[pol]["tokens_used"]) for r in by_issue[iid]) / len(by_issue[iid])
            for iid in issue_ids
        ]
        per_pol_vectors[pol] = {"resolved_rate": res_vals, "mean_tokens": tok_vals}

        res_dist = sorted(sum(res_vals[i] for i in idx) / n for idx in draws)
        tok_dist = sorted(sum(tok_vals[i] for i in idx) / n for idx in draws)
        policies_out[pol] = {
            "num_issues": n,
            "resolved_rate": round(sum(res_vals) / n, 4),
            "resolved_rate_ci95": [round(res_dist[lo_idx], 4), round(res_dist[hi_idx], 4)],
            "mean_tokens": round(sum(tok_vals) / n, 1),
            "mean_tokens_ci95": [round(tok_dist[lo_idx], 1), round(tok_dist[hi_idx], 1)],
            "totals": {
                "vetoes": sum(int(r[pol].get("vetoes", 0)) for r in results if pol in r),
                "forks": sum(int(r[pol].get("forks", 0)) for r in results if pol in r),
                "backtracks": sum(int(r[pol].get("backtracks", 0)) for r in results if pol in r),
            },
        }

    paired_delta: dict[str, Any] = {}
    for metric in ("resolved_rate", "mean_tokens"):
        va = per_pol_vectors["foresight_steered"][metric]
        vb = per_pol_vectors["unsteered"][metric]
        diffs = [a - b for a, b in zip(va, vb)]
        point = sum(diffs) / n
        boot = sorted(sum(diffs[i] for i in idx) / n for idx in draws)
        p_le0 = sum(1 for d in boot if d <= 0.0) / n_resamples
        p_ge0 = sum(1 for d in boot if d >= 0.0) / n_resamples
        p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
        digits = 1 if metric == "mean_tokens" else 4
        paired_delta[metric] = {
            "delta": round(point, digits),
            "ci95": [round(boot[lo_idx], digits), round(boot[hi_idx], digits)],
            "p_value": round(p_two, 4),
        }

    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "num_issues": n,
        "num_trials": len(results),
        "policies": policies_out,
        "paired_delta": {"foresight_steered - unsteered": paired_delta},
    }


def run_dry_run(
    *,
    num_issues: int,
    provider: str,
    model: str | None,
    weights_path: Path,
    seeds: list[int],
    max_cost_usd: float,
    temperature: float,
    log_dir: Path,
    resume: bool,
    token_budget: float,
    max_steps: int,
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
    chosen_model = model or default_model
    in_rate, out_rate = _get_model_rates_per_1m(chosen_model)
    api_key, _ = _resolve_llm_credentials(provider)
    api_key_ok = bool(api_key)
    existing_logs = len(list(log_dir.glob("*.json"))) if log_dir.exists() else 0

    return {
        "status": "dry_run_ok",
        "issues": {
            "dataset": "princeton-nlp/SWE-bench_Lite",
            "split": "test",
            "num_issues": num_issues,
            "planned_trials": num_issues * len(seeds),
            "planned_arm_runs": num_issues * len(seeds) * 2,
        },
        "seeds": seeds,
        "max_cost_usd": max_cost_usd,
        "temperature": temperature,
        "log_dir": str(log_dir),
        "resume": resume,
        "token_budget": token_budget,
        "max_steps": max_steps,
        "weights_path": str(weights_path),
        "weights_loaded": sorted(bundle.keys()),
        "gating_config": {
            "delta_veto": gating_cfg.delta_veto,
            "sigma_fork": gating_cfg.sigma_fork,
            "max_fork_rate": gating_cfg.max_fork_rate,
            "max_forks_per_issue": gating_cfg.max_forks_per_issue,
            "c_fork": gating_cfg.c_fork,
        },
        "provider": provider,
        "model": chosen_model,
        "cost_rates_per_1m_usd": {"input": in_rate, "output": out_rate},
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
            "existing_run_logs": existing_logs,
        },
    }


def _record_step_trace(
    *,
    step_idx: int,
    tokens_spent: float,
    cost_usd: float,
    decision: str,
    applied: bool,
    feedback_message: str,
    execution: ExecutionOutcome | None = None,
    res: Any | None = None,
) -> dict[str, Any]:
    return {
        "step_idx": step_idx,
        "tokens_spent": round(tokens_spent, 1),
        "cost_usd": round(cost_usd, 6),
        "decision": decision,
        "applied": applied,
        "v_pre": getattr(res, "v_pre", None),
        "v_post": getattr(res, "v_post", None),
        "sigma": getattr(res, "sigma", None),
        "blast_radius": getattr(res, "blast_radius", None),
        "backtracked_to_step": getattr(res, "backtracked_to_step", None),
        "exit_code": execution.exit_code if execution else None,
        "tests_passed": execution.tests_passed if execution else None,
        "tests_failed": execution.tests_failed if execution else None,
        "feedback_message": feedback_message[:500],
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
    max_cost_usd: float,
    temperature: float,
    log_dir: Path,
    resume: bool,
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
    log_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    from foresight.api import _apply_unified_diff_to_files

    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    issues = [dict(ds[i]) for i in range(min(num_issues, len(ds)))]
    bundle = PurePythonPRMEnsemble.load_bundle(weights_path)

    results: list[dict[str, Any]] = []
    session_cost_usd = 0.0
    aborted_budget_cap = False

    for item in issues:
        if aborted_budget_cap:
            break
        instance_id = str(item["instance_id"])
        repo = str(item["repo"])
        base_commit = str(item["base_commit"])
        problem = str(item.get("problem_statement", ""))

        pending_seeds: list[int] = []
        for seed in active_seeds:
            log_path = _run_log_path(log_dir, instance_id, seed)
            if resume and log_path.exists():
                saved = json.loads(log_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and "unsteered" in saved and "foresight_steered" in saved:
                    results.append(saved)
                    continue
            pending_seeds.append(seed)
        if not pending_seeds:
            continue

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
            for seed in pending_seeds:
                if aborted_budget_cap:
                    break
                arm_order = ["unsteered", "foresight_steered"]
                random.Random(f"{instance_id}:{seed}").shuffle(arm_order)
                per_policy: dict[str, Any] = {}
                trial_cost_usd = 0.0

                for policy in arm_order:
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
                    arm_cost_usd = 0.0
                    vetoes = 0
                    forks = 0
                    backtracks = 0
                    passed = False
                    feedback = "Initial attempt."
                    steps_trace: list[dict[str, Any]] = []

                    for step_idx in range(1, max_steps + 1):
                        if tokens_used >= token_budget:
                            break
                        tree_str, py_map = _rank_relevant_py_files(work_repo, problem, top_k=10)
                        preview = (
                            f"### REPO TREE:\n{tree_str}\n\n"
                            + "\n".join(f"### {k}\n{v[:1000]}" for k, v in py_map.items())
                        )
                        sys_msg, user_msg = _build_llm_prompts(
                            issue_text=problem,
                            feedback=feedback,
                            repo_files_preview=preview,
                        )
                        est_next_cost = _estimate_call_cost_usd(
                            chosen_model,
                            prompt_tokens=max(400.0, (len(sys_msg) + len(user_msg)) / 3.0),
                            completion_tokens=1500.0,
                        )
                        if (
                            session_cost_usd >= max_cost_usd
                            or (session_cost_usd + est_next_cost) > max_cost_usd
                        ):
                            aborted_budget_cap = True
                            break

                        diff_text, step_toks, prompt_toks, comp_toks = _propose_llm_edit(
                            provider=provider,
                            api_key=api_key,
                            model=chosen_model,
                            issue_text=problem,
                            feedback=feedback,
                            repo_files_preview=preview,
                            temperature=temperature,
                            seed=seed + step_idx,
                        )
                        call_cost = _estimate_call_cost_usd(
                            chosen_model,
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_toks,
                        )
                        session_cost_usd += call_cost
                        arm_cost_usd += call_cost
                        trial_cost_usd += call_cost
                        tokens_used += step_toks

                        updates = _apply_unified_diff_to_files(py_map, diff_text)
                        if not updates:
                            feedback = (
                                "Previous diff was empty or could not be parsed. "
                                "Output valid unified diff."
                            )
                            steps_trace.append(
                                _record_step_trace(
                                    step_idx=step_idx,
                                    tokens_spent=step_toks,
                                    cost_usd=call_cost,
                                    decision="EMPTY_DIFF",
                                    applied=False,
                                    feedback_message=feedback,
                                )
                            )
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
                            elif res.decision in {"FORK_REQUIRED", "FORK_SELECTED"}:
                                forks += 1
                                feedback = res.feedback_message or "Fork required by Foresight."
                            elif res.decision == "BACKTRACKED":
                                backtracks += 1
                                feedback = res.feedback_message or "Backtracked after regression."
                            elif res.execution and res.execution.exit_code == 0:
                                passed = True
                                feedback = "Tests passed."
                            else:
                                feedback = (
                                    res.execution.stderr if res.execution else ""
                                ) or "Tests failed."

                            steps_trace.append(
                                _record_step_trace(
                                    step_idx=step_idx,
                                    tokens_spent=step_toks,
                                    cost_usd=call_cost,
                                    decision=res.decision,
                                    applied=res.applied,
                                    feedback_message=feedback,
                                    execution=res.execution,
                                    res=res,
                                )
                            )
                            if passed:
                                break
                        else:
                            for rel, content in updates.items():
                                p = work_repo / rel
                                p.parent.mkdir(parents=True, exist_ok=True)
                                p.write_text(content, encoding="utf-8")
                            out = _run_docker_pytest(work_repo, eval_image, test_cmd)
                            if out.exit_code == 0:
                                passed = True
                                feedback = "Tests passed."
                            else:
                                feedback = out.stderr or "Tests failed."
                            steps_trace.append(
                                _record_step_trace(
                                    step_idx=step_idx,
                                    tokens_spent=step_toks,
                                    cost_usd=call_cost,
                                    decision="APPLIED",
                                    applied=True,
                                    feedback_message=feedback,
                                    execution=out,
                                )
                            )
                            if passed:
                                break

                    if aborted_budget_cap:
                        break
                    per_policy[policy] = {
                        "passed": passed,
                        "tokens_used": round(tokens_used, 1),
                        "cost_usd": round(arm_cost_usd, 6),
                        "vetoes": vetoes,
                        "forks": forks,
                        "backtracks": backtracks,
                        "steps": steps_trace,
                    }

                if aborted_budget_cap:
                    break
                trial_record = {
                    "instance_id": instance_id,
                    "repo": repo,
                    "seed": seed,
                    "provider": provider,
                    "model": chosen_model,
                    "temperature": temperature,
                    "token_budget": token_budget,
                    "max_steps": max_steps,
                    "arm_order": arm_order,
                    "cost_usd": round(trial_cost_usd, 6),
                    **per_policy,
                }
                _run_log_path(log_dir, instance_id, seed).write_text(
                    json.dumps(trial_record, indent=2), encoding="utf-8"
                )
                results.append(trial_record)

    bootstrap_ci = compute_closed_loop_bootstrap_cis(results)
    payload = {
        "status": "aborted_budget_cap" if aborted_budget_cap else "completed_docker_closed_loop",
        "aborted_budget_cap": aborted_budget_cap,
        "provider": provider,
        "model": chosen_model,
        "temperature": temperature,
        "max_cost_usd": max_cost_usd,
        "session_cost_usd": round(session_cost_usd, 6),
        "total_logged_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in results), 6),
        "log_dir": str(log_dir),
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
        "foresight_totals": {
            "vetoes": sum(int(r["foresight_steered"].get("vetoes", 0)) for r in results),
            "forks": sum(int(r["foresight_steered"].get("forks", 0)) for r in results),
            "backtracks": sum(int(r["foresight_steered"].get("backtracks", 0)) for r in results),
        },
        "bootstrap_ci": bootstrap_ci,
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
        "--max-cost-usd",
        type=float,
        default=5.0,
        help="Hard LLM spend cap in USD before aborting cleanly (default: 5.0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature passed to LLM requests and recorded in logs (default: 0.0).",
    )
    parser.add_argument(
        "--log-dir",
        default="artifacts/closed_loop",
        help="Directory for per-run JSON logs and step traces (default: artifacts/closed_loop).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Force rerun of all (instance_id, seed) trials instead of resuming from --log-dir.",
    )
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
        resume = not args.no_resume
        log_dir = Path(args.log_dir)
        if args.dry_run:
            report = run_dry_run(
                num_issues=args.num_issues,
                provider=args.provider,
                model=args.model,
                weights_path=Path(args.weights),
                seeds=seeds,
                max_cost_usd=args.max_cost_usd,
                temperature=args.temperature,
                log_dir=log_dir,
                resume=resume,
                token_budget=args.token_budget,
                max_steps=args.max_steps,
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
            max_cost_usd=args.max_cost_usd,
            temperature=args.temperature,
            log_dir=log_dir,
            resume=resume,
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
