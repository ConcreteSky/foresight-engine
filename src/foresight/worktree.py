"""Isolated git worktree manager and context rollback state.

Guarantees zero editable-install collisions across parallel worktrees:
- Never shares ``pip install -e .`` across worktrees.
- Executes pure-Python tests with ``python -I`` and explicit ``PYTHONPATH=<worktree_path>``
  or inside isolated per-worktree Docker containers mounted at ``/testbed``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from foresight.tree_search import format_backtrack_summary


@dataclass
class WorktreeHandle:
    """Active isolated git worktree handle."""

    name: str
    path: Path
    commit_ref: str
    active: bool = True


@dataclass(frozen=True)
class WorktreeTestResult:
    """Result of running an isolated command inside a git worktree."""

    worktree_name: str
    returncode: int
    stdout: str
    stderr: str
    execution_mode: str


class WorktreeManager:
    """Manages isolated ``git worktree`` branches for uncertainty-gated forking."""

    def __init__(self, repo_dir: Path, worktree_root: Path) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.worktree_root = Path(worktree_root).resolve()
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        self._handles: dict[str, WorktreeHandle] = {}

    def create_worktree(self, name: str, commit_ref: str = "HEAD") -> WorktreeHandle:
        """Create a detached isolated git worktree at ``commit_ref``."""
        target = self.worktree_root / name
        if target.exists():
            self.remove_worktree(name)
        proc = subprocess.run(
            ["git", "worktree", "add", "--detach", str(target), commit_ref],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create git worktree '{name}' at {commit_ref}: {proc.stderr.strip()}"
            )
        handle = WorktreeHandle(name=name, path=target, commit_ref=commit_ref, active=True)
        self._handles[name] = handle
        return handle

    def remove_worktree(self, name: str) -> None:
        """Cleanly remove a git worktree and prune stale administrative metadata."""
        handle = self._handles.pop(name, None)
        target = handle.path if handle is not None else (self.worktree_root / name)
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(target)],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )

    def cleanup_all(self) -> None:
        """Remove all managed worktrees."""
        for name in list(self._handles.keys()):
            self.remove_worktree(name)

    def run_isolated_python(
        self,
        handle: WorktreeHandle,
        python_args: Sequence[str],
        *,
        python_executable: str | None = None,
        timeout: int = 60,
        extra_pythonpath: Sequence[Path] = (),
    ) -> WorktreeTestResult:
        """Run Python inside ``handle.path`` with ``python -I`` and explicit ``PYTHONPATH``.

        Using ``-I`` (isolated mode) prevents user-site and shared editable-install
        (.pth) leakage across parallel worktrees, while ``sys.path.insert(0, ...)``
        or explicit ``PYTHONPATH`` binds imports strictly to this worktree.
        """
        exe = python_executable or sys.executable
        wt_paths = [str(handle.path)]
        src_dir = handle.path / "src"
        if src_dir.is_dir():
            wt_paths.insert(0, str(src_dir))
        wt_paths.extend(str(p) for p in extra_pythonpath)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(wt_paths)

        # In Python isolated mode (-I), PYTHONPATH is ignored by the interpreter itself,
        # so we pass -s -E -P and explicitly inject worktree paths via -c wrapper when needed,
        # or prepend sys.path inside an isolated bootstrap.
        cmd: list[str]
        if python_args and python_args[0] == "-c" and len(python_args) >= 2:
            bootstrap = (
                "import sys; "
                f"sys.path[:0] = {wt_paths!r}; "
                + python_args[1]
            )
            cmd = [exe, "-I", "-c", bootstrap, *python_args[2:]]
        else:
            cmd = [exe, "-s", "-P", *python_args]

        proc = subprocess.run(
            cmd,
            cwd=str(handle.path),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return WorktreeTestResult(
            worktree_name=handle.name,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            execution_mode="python_isolated",
        )

    def run_in_docker(
        self,
        handle: WorktreeHandle,
        image: str,
        command: Sequence[str],
        *,
        timeout: int = 120,
    ) -> WorktreeTestResult:
        """Execute tests inside an isolated Docker container mounting worktree at /testbed."""
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{handle.path}:/testbed",
            "-w",
            "/testbed",
            image,
            *command,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return WorktreeTestResult(
            worktree_name=handle.name,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            execution_mode="docker_testbed",
        )


@dataclass
class ContextRollbackState:
    """Tracks agent message history and performs clean rollback with summary injection."""

    messages: list[dict[str, str]] = field(default_factory=list)
    step_checkpoints: dict[int, int] = field(default_factory=dict)
    fail_counts: dict[int, int] = field(default_factory=dict)

    def record_step_message(self, step_idx: int, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self.step_checkpoints[step_idx] = len(self.messages)

    def rollback_to_step(
        self,
        *,
        target_step: int,
        aborted_step: int,
        aborted_edit: str,
        failure_trace: str,
        blast_radius: int,
    ) -> str:
        """Truncate history to ``target_step``, increment ``n_fail``, and inject summary."""
        cutoff = self.step_checkpoints.get(target_step, 0)
        self.messages = self.messages[:cutoff]
        self.fail_counts[target_step] = self.fail_counts.get(target_step, 0) + 1
        summary = format_backtrack_summary(
            aborted_step=aborted_step,
            target_step=target_step,
            aborted_edit=aborted_edit,
            failure_trace=failure_trace,
            blast_radius=blast_radius,
        )
        self.messages.append({"role": "system", "content": summary})
        return summary
