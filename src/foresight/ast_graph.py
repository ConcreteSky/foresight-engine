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
    """Per-file AST metadata extracted in a single pass with import bindings."""

    rel_path: str
    parse_ok: bool
    defined_symbols: tuple[str, ...]
    called_symbols: tuple[str, ...]
    cyclomatic_complexity: int
    imported_modules: tuple[str, ...] = ()
    imported_symbols: tuple[tuple[str, str], ...] = ()
    module_aliases: tuple[tuple[str, str], ...] = ()


_GENERIC_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "get",
        "set",
        "run",
        "parse",
        "validate",
        "close",
        "open",
        "read",
        "write",
        "update",
        "delete",
        "create",
        "save",
        "load",
        "main",
        "format",
        "render",
        "process",
        "handle",
        "execute",
        "call",
        "apply",
        "check",
        "reset",
        "clear",
        "copy",
        "items",
        "keys",
        "values",
        "append",
        "pop",
        "strip",
        "split",
        "join",
    }
)


def _path_to_module_candidates(rel_path: str) -> set[str]:
    """Return dotted module names that could legally import ``rel_path``."""
    norm = _normalize_rel_path(rel_path)
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return set()
    cands: set[str] = set()
    # Full dotted path plus suffixes (e.g. src/pkg/core.py -> src.pkg.core, pkg.core, core)
    for i in range(len(parts)):
        cands.add(".".join(parts[i:]))
    return cands


def _resolve_relative_module(rel_path: str, module: str | None, level: int) -> str:
    """Resolve relative ``from .mod import x`` against ``rel_path``'s package."""
    if level <= 0:
        return module or ""
    norm = _normalize_rel_path(rel_path)
    parts = [p for p in norm.split("/") if p]
    # Drop filename to get package components
    pkg_parts = parts[:-1]
    up = max(0, level - 1)
    if up > 0:
        pkg_parts = pkg_parts[:-up] if up <= len(pkg_parts) else []
    if module:
        pkg_parts.extend(module.split("."))
    return ".".join(p for p in pkg_parts if p)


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
    """Parse a single Python source string into defined/called symbols, imports, and complexity."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError, TypeError):
        return FileASTSummary(
            rel_path=rel_path,
            parse_ok=False,
            defined_symbols=(),
            called_symbols=(),
            cyclomatic_complexity=0,
            imported_modules=(),
            imported_symbols=(),
            module_aliases=(),
        )

    defined: set[str] = set()
    called: set[str] = set()
    imported_modules: set[str] = set()
    imported_symbols: set[tuple[str, str]] = set()
    module_aliases: set[tuple[str, str]] = set()
    symbol_alias_map: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                imported_modules.add(mod)
                bound = alias.asname or mod.split(".")[0]
                module_aliases.add((bound, mod))
        elif isinstance(node, ast.ImportFrom):
            resolved_mod = _resolve_relative_module(rel_path, node.module, node.level)
            if resolved_mod:
                imported_modules.add(resolved_mod)
            for alias in node.names:
                if alias.name != "*":
                    called.add(alias.name)
                    if resolved_mod:
                        imported_symbols.add((resolved_mod, alias.name))
                        if alias.asname:
                            symbol_alias_map[alias.asname] = alias.name
                            module_aliases.add((alias.asname, f"{resolved_mod}.{alias.name}"))
                        else:
                            module_aliases.add((alias.name, f"{resolved_mod}.{alias.name}"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(symbol_alias_map.get(func.id, func.id))
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)

    return FileASTSummary(
        rel_path=rel_path,
        parse_ok=True,
        defined_symbols=tuple(sorted(defined)),
        called_symbols=tuple(sorted(called)),
        cyclomatic_complexity=compute_cyclomatic_complexity(tree),
        imported_modules=tuple(sorted(imported_modules)),
        imported_symbols=tuple(sorted(imported_symbols)),
        module_aliases=tuple(sorted(module_aliases)),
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
                    "imported_modules": list(s.imported_modules),
                    "imported_symbols": [list(pair) for pair in s.imported_symbols],
                    "module_aliases": [list(pair) for pair in s.module_aliases],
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
                imported_modules=tuple(item.get("imported_modules", ())),
                imported_symbols=tuple(
                    (str(p[0]), str(p[1])) for p in item.get("imported_symbols", ()) if len(p) == 2
                ),
                module_aliases=tuple(
                    (str(p[0]), str(p[1])) for p in item.get("module_aliases", ()) if len(p) == 2
                ),
            )
            if summary.parse_ok:
                graph._add_file_edges(summary)
        return graph

    def _caller_matches_target(
        self,
        caller: FileASTSummary,
        target_file: str,
        sym: str,
        def_files_for_sym: set[str],
    ) -> bool:
        """Return True only when ``caller`` imports ``target_file``/``sym`` or calls a unique repo symbol."""
        target_mods = _path_to_module_candidates(target_file)
        # 1. Explicit import of target module + symbol reference
        for imp_mod, imp_sym in caller.imported_symbols:
            if imp_sym == sym and imp_mod in target_mods:
                return True
            # e.g., `from pkg import core` then `core.parse()`
            if f"{imp_mod}.{imp_sym}" in target_mods and sym in caller.called_symbols:
                return True
        for imp_mod in caller.imported_modules:
            if imp_mod in target_mods and sym in caller.called_symbols:
                return True
        for _, full_mod in caller.module_aliases:
            if full_mod in target_mods and sym in caller.called_symbols:
                return True

        # 2. If caller imported `sym` explicitly from some OTHER module, never attribute to target_file
        for imp_mod, imp_sym in caller.imported_symbols:
            if imp_sym == sym and imp_mod not in target_mods:
                return False

        # 3. Fallback ONLY for uniquely defined non-generic repo symbols
        if (
            len(def_files_for_sym) == 1
            and target_file in def_files_for_sym
            and sym not in _GENERIC_METHOD_NAMES
            and sym not in caller.defined_symbols
            and sym in caller.called_symbols
        ):
            return True
        return False

    def caller_edges_for(
        self,
        modified_paths: set[str],
        touched_symbols: tuple[str, ...] | set[str],
        per_file_symbols: Mapping[str, set[str]] | None = None,
    ) -> list[dict[str, str]]:
        """Return import/module-qualified cross-file caller edges ``(caller -> target, symbol)``."""
        def_files: dict[str, set[str]] = defaultdict(set)
        for rel, summary in self.files.items():
            for dsym in summary.defined_symbols:
                def_files[dsym].add(rel)

        edges: list[dict[str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for target_file in sorted(modified_paths):
            if per_file_symbols is not None and target_file in per_file_symbols:
                syms = sorted(per_file_symbols[target_file])
            else:
                target_sum = self.files.get(target_file)
                if target_sum is not None:
                    syms = sorted(set(target_sum.defined_symbols) & set(touched_symbols))
                    if not syms:
                        syms = sorted(touched_symbols)
                else:
                    syms = sorted(touched_symbols)
            for sym in syms:
                defs = set(def_files.get(sym, ())) | {target_file}
                for caller_file in sorted(self.symbol_callers.get(sym, ())):
                    if caller_file in modified_paths:
                        continue
                    caller_sum = self.files.get(caller_file)
                    if caller_sum is None:
                        continue
                    if not self._caller_matches_target(caller_sum, target_file, sym, defs):
                        continue
                    key = (caller_file, target_file, sym)
                    if key not in seen:
                        seen.add(key)
                        edges.append({"source": caller_file, "target": target_file, "symbol": sym})
        return edges

    def update_files(self, modified_sources: Mapping[str, str | None]) -> BlastRadiusResult:
        """Incrementally update ONLY the modified files and compute import-qualified blast radius.

        Passing ``None`` as source represents file deletion. If any modified Python
        file fails ``ast.parse()``, records ``ast_parse_ok = 0``, preserves the last
        valid fan-in, and continues cleanly without crashing.
        """
        ast_parse_ok = 1
        syntax_errors = 0
        cyclomatic_delta = 0
        touched_symbols: set[str] = set()
        per_file_touched: dict[str, set[str]] = {}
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
                per_file_touched[rel] = set(old_symbols)
                cyclomatic_delta -= old_complexity
                self._remove_file_edges(rel)
                continue

            new_summary = parse_python_file_summary(rel, new_source)
            if not new_summary.parse_ok:
                ast_parse_ok = 0
                syntax_errors += 1
                touched_symbols.update(old_symbols)
                per_file_touched[rel] = set(old_symbols)
                continue

            file_syms = old_symbols | set(new_summary.defined_symbols)
            touched_symbols.update(file_syms)
            per_file_touched[rel] = file_syms
            cyclomatic_delta += new_summary.cyclomatic_complexity - old_complexity
            self._remove_file_edges(rel)
            self._add_file_edges(new_summary)

        if ast_parse_ok == 0 and not touched_symbols:
            fan_in = self.last_valid_fan_in
            impacted: tuple[str, ...] = ()
        else:
            edges = self.caller_edges_for(modified_paths, touched_symbols, per_file_touched)
            impacted_set = {e["source"] for e in edges}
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
