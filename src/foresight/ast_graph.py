"""Cached base-commit Python AST call-graph with incremental file updates.

Builds the repo-wide ``symbol -> callers`` index ONCE per ``base_commit`` and
caches it on disk and in memory. At each trajectory step t, only the 1-3 files
modified at step t are incrementally re-parsed. Syntax errors in intermediate
edits are handled gracefully (``ast_parse_ok = 0``) without crashing.
"""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class FileASTSummary:
    """Per-file AST metadata extracted in a single pass."""

    rel_path: str
    parse_ok: bool
    defined_symbols: tuple[str, ...]
    called_symbols: tuple[str, ...]
    cyclomatic_complexity: int


@dataclass(frozen=True)
class BlastRadiusResult:
    """Incremental static blast-radius metrics for a proposed edit."""

    ast_parse_ok: int
    syntax_error_count: int
    call_graph_fan_in: int
    cyclomatic_delta: int
    touched_symbols: tuple[str, ...]
    impacted_files: tuple[str, ...]


_COMPLEXITY_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.IfExp,
    ast.Assert,
    ast.Match,
)


def compute_cyclomatic_complexity(tree: ast.AST) -> int:
    """Compute McCabe-style cyclomatic complexity for a Python AST."""
    complexity = 1
    for node in ast.walk(tree):
        if isinstance(node, _COMPLEXITY_NODES):
            complexity += 1
        elif isinstance(node, ast.BoolOp):
            complexity += max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            complexity += 1 + len(node.ifs)
    return complexity


def parse_python_file_summary(rel_path: str, source: str) -> FileASTSummary:
    """Parse a single Python source string into defined/called symbols and complexity."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError, TypeError):
        return FileASTSummary(
            rel_path=rel_path,
            parse_ok=False,
            defined_symbols=(),
            called_symbols=(),
            cyclomatic_complexity=0,
        )

    defined: set[str] = set()
    called: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    called.add(alias.name)

    return FileASTSummary(
        rel_path=rel_path,
        parse_ok=True,
        defined_symbols=tuple(sorted(defined)),
        called_symbols=tuple(sorted(called)),
        cyclomatic_complexity=compute_cyclomatic_complexity(tree),
    )


def _normalize_rel_path(path: str | Path) -> str:
    return str(path).replace("\\", "/").lstrip("./")


def _safe_cache_key(repo: str, base_commit: str) -> str:
    safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "_", repo)
    safe_commit = re.sub(r"[^A-Za-z0-9._-]+", "_", base_commit)[:16]
    return f"{safe_repo}__{safe_commit}.json"


@dataclass
class ASTCallGraph:
    """Repo-wide symbol->callers AST index with incremental updates and disk cache."""

    repo: str = ""
    base_commit: str = ""
    files: dict[str, FileASTSummary] = field(default_factory=dict)
    symbol_callers: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    last_valid_fan_in: int = 0

    def _add_file_edges(self, summary: FileASTSummary) -> None:
        self.files[summary.rel_path] = summary
        for sym in summary.called_symbols:
            self.symbol_callers[sym].add(summary.rel_path)

    def _remove_file_edges(self, rel_path: str) -> None:
        old = self.files.pop(rel_path, None)
        if old is None:
            return
        for sym in old.called_symbols:
            callers = self.symbol_callers.get(sym)
            if callers is not None:
                callers.discard(rel_path)
                if not callers:
                    del self.symbol_callers[sym]

    @classmethod
    def from_directory(
        cls,
        root_dir: Path,
        repo: str = "",
        base_commit: str = "",
        cache_dir: Path | None = None,
    ) -> "ASTCallGraph":
        """Build or load cached AST call graph for all .py files under ``root_dir``."""
        if cache_dir is not None and repo and base_commit:
            cache_path = cache_dir / _safe_cache_key(repo, base_commit)
            if cache_path.exists():
                return cls.load_cache(cache_path)

        graph = cls(repo=repo, base_commit=base_commit)
        skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox", "build"}
        for py_file in sorted(root_dir.rglob("*.py")):
            if any(part in skip_dirs for part in py_file.parts):
                continue
            rel = _normalize_rel_path(py_file.relative_to(root_dir))
            try:
                source = py_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            summary = parse_python_file_summary(rel, source)
            if summary.parse_ok:
                graph._add_file_edges(summary)

        if cache_dir is not None and repo and base_commit:
            graph.save_cache(cache_dir / _safe_cache_key(repo, base_commit))
        return graph

    @classmethod
    def from_sources(
        cls,
        sources: Mapping[str, str],
        repo: str = "",
        base_commit: str = "",
    ) -> "ASTCallGraph":
        """Build an AST call graph directly from an in-memory ``{rel_path: code}`` map."""
        graph = cls(repo=repo, base_commit=base_commit)
        for raw_path, code in sorted(sources.items()):
            rel = _normalize_rel_path(raw_path)
            summary = parse_python_file_summary(rel, code)
            if summary.parse_ok:
                graph._add_file_edges(summary)
        return graph

    def clone(self) -> "ASTCallGraph":
        """Create an independent shallow-deep copy for branching/incremental rollouts."""
        copied = ASTCallGraph(
            repo=self.repo,
            base_commit=self.base_commit,
            files=dict(self.files),
            symbol_callers=defaultdict(
                set, {sym: set(callers) for sym, callers in self.symbol_callers.items()}
            ),
            last_valid_fan_in=self.last_valid_fan_in,
        )
        return copied

    def save_cache(self, cache_path: Path) -> None:
        """Persist base-commit AST index to JSON cache."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "repo": self.repo,
            "base_commit": self.base_commit,
            "files": {
                rel: {
                    "parse_ok": s.parse_ok,
                    "defined_symbols": list(s.defined_symbols),
                    "called_symbols": list(s.called_symbols),
                    "cyclomatic_complexity": s.cyclomatic_complexity,
                }
                for rel, s in self.files.items()
            },
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load_cache(cls, cache_path: Path) -> "ASTCallGraph":
        """Load cached base-commit AST index from JSON."""
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        graph = cls(repo=data.get("repo", ""), base_commit=data.get("base_commit", ""))
        for rel, item in data.get("files", {}).items():
            summary = FileASTSummary(
                rel_path=rel,
                parse_ok=bool(item.get("parse_ok", True)),
                defined_symbols=tuple(item.get("defined_symbols", ())),
                called_symbols=tuple(item.get("called_symbols", ())),
                cyclomatic_complexity=int(item.get("cyclomatic_complexity", 1)),
            )
            if summary.parse_ok:
                graph._add_file_edges(summary)
        return graph

    def update_files(self, modified_sources: Mapping[str, str | None]) -> BlastRadiusResult:
        """Incrementally update ONLY the modified files and compute blast radius.

        Passing ``None`` as source represents file deletion. If any modified Python
        file fails ``ast.parse()``, records ``ast_parse_ok = 0``, preserves the last
        valid fan-in, and continues cleanly without crashing.
        """
        ast_parse_ok = 1
        syntax_errors = 0
        cyclomatic_delta = 0
        touched_symbols: set[str] = set()
        modified_paths: set[str] = set()

        for raw_path, new_source in modified_sources.items():
            rel = _normalize_rel_path(raw_path)
            if not rel.endswith(".py"):
                continue
            modified_paths.add(rel)
            old_summary = self.files.get(rel)
            old_complexity = old_summary.cyclomatic_complexity if old_summary else 0
            old_symbols = set(old_summary.defined_symbols) if old_summary else set()

            if new_source is None:
                # File deleted
                touched_symbols.update(old_symbols)
                cyclomatic_delta -= old_complexity
                self._remove_file_edges(rel)
                continue

            new_summary = parse_python_file_summary(rel, new_source)
            if not new_summary.parse_ok:
                ast_parse_ok = 0
                syntax_errors += 1
                touched_symbols.update(old_symbols)
                continue

            touched_symbols.update(old_symbols | set(new_summary.defined_symbols))
            cyclomatic_delta += new_summary.cyclomatic_complexity - old_complexity
            self._remove_file_edges(rel)
            self._add_file_edges(new_summary)

        if ast_parse_ok == 0 and not touched_symbols:
            fan_in = self.last_valid_fan_in
            impacted: tuple[str, ...] = ()
        else:
            impacted_set: set[str] = set()
            for sym in touched_symbols:
                for caller_file in self.symbol_callers.get(sym, ()):
                    if caller_file not in modified_paths:
                        impacted_set.add(caller_file)
            fan_in = len(impacted_set)
            impacted = tuple(sorted(impacted_set))
            if ast_parse_ok == 1:
                self.last_valid_fan_in = fan_in
            elif fan_in == 0:
                fan_in = self.last_valid_fan_in

        return BlastRadiusResult(
            ast_parse_ok=ast_parse_ok,
            syntax_error_count=syntax_errors,
            call_graph_fan_in=fan_in,
            cyclomatic_delta=cyclomatic_delta,
            touched_symbols=tuple(sorted(touched_symbols)),
            impacted_files=impacted,
        )
