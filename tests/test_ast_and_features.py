"""Tests for cached incremental AST call-graph, broken-syntax resilience, and diff splitting."""

from __future__ import annotations

from pathlib import Path

from foresight.ast_graph import ASTCallGraph
from foresight.features import compute_thrash_ratio, is_test_file, split_source_and_test_diff


def test_cached_ast_incremental_equivalence(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    (repo_dir / "pkg").mkdir(parents=True)
    (repo_dir / "pkg" / "core.py").write_text(
        "def compute(x):\n    if x > 0:\n        return x + 1\n    return 0\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "caller_a.py").write_text(
        "from pkg.core import compute\ndef run_a():\n    return compute(1)\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "caller_b.py").write_text(
        "from pkg.core import compute\ndef run_b():\n    return compute(2)\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "cache"
    g1 = ASTCallGraph.from_directory(repo_dir, repo="org/repo", base_commit="deadbeef", cache_dir=cache_dir)
    # Reload from disk cache
    g_cached = ASTCallGraph.from_directory(
        repo_dir, repo="org/repo", base_commit="deadbeef", cache_dir=cache_dir
    )
    assert g1.files == g_cached.files
    assert g1.symbol_callers == g_cached.symbol_callers

    # Incrementally update pkg/core.py and compare against fresh full re-parse
    updated_core = (
        "def compute(x):\n"
        "    if x > 0 and x < 10:\n"
        "        for i in range(x):\n"
        "            x += i\n"
        "        return x\n"
        "    return 0\n"
    )
    blast = g_cached.update_files({"pkg/core.py": updated_core})
    assert blast.ast_parse_ok == 1
    assert blast.call_graph_fan_in == 2
    assert blast.cyclomatic_delta > 0
    assert set(blast.impacted_files) == {"pkg/caller_a.py", "pkg/caller_b.py"}

    (repo_dir / "pkg" / "core.py").write_text(updated_core, encoding="utf-8")
    g_fresh = ASTCallGraph.from_directory(repo_dir)
    assert g_cached.files == g_fresh.files
    assert g_cached.symbol_callers == g_fresh.symbol_callers


def test_broken_syntax_resilience() -> None:
    graph = ASTCallGraph.from_sources(
        {
            "app/service.py": "def helper():\n    return 42\n",
            "app/consumer.py": "from app.service import helper\ndef main():\n    return helper()\n",
        }
    )
    ok_res = graph.update_files({"app/service.py": "def helper():\n    return 43\n"})
    assert ok_res.ast_parse_ok == 1
    assert ok_res.call_graph_fan_in == 1

    # Introduce broken Python syntax; must not raise and must record ast_parse_ok = 0
    bad_res = graph.update_files({"app/service.py": "def helper(:\n    return ???\n"})
    assert bad_res.ast_parse_ok == 0
    assert bad_res.syntax_error_count == 1
    assert bad_res.call_graph_fan_in == 1  # Carried forward last valid fan-in


def test_source_vs_test_diff_splitter_never_penalizes_tests() -> None:
    diff = """diff --git a/src/calc.py b/src/calc.py
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,2 +1,3 @@
 def add(a, b):
-    return a - b
+    return a + b
diff --git a/tests/test_calc.py b/tests/test_calc.py
--- a/tests/test_calc.py
+++ b/tests/test_calc.py
@@ -0,0 +1,5 @@
+def test_add():
+    assert 1 + 1 == 2
+    assert 2 + 2 == 4
"""
    metrics = split_source_and_test_diff(diff)
    assert is_test_file("tests/test_calc.py")
    assert not is_test_file("src/calc.py")
    assert metrics.source_diff_lines == 2
    assert metrics.test_diff_lines == 3
    assert metrics.source_files == ("src/calc.py",)
    assert metrics.test_files == ("tests/test_calc.py",)


def test_thrash_ratio_detects_repeated_edits() -> None:
    history = [{"a.py"}, {"b.py"}, {"a.py"}]
    assert compute_thrash_ratio(history, ["a.py"]) > 0.5
    assert compute_thrash_ratio(history, ["c.py"]) == 0.0


def test_import_qualified_ast_prevents_name_collisions() -> None:
    """alpha.py:parse() must NOT count as a caller of beta.py:parse() without importing beta."""
    graph = ASTCallGraph.from_sources(
        {
            "alpha.py": "def parse(text):\n    return text.strip()\n\ndef work(x):\n    return parse(x)\n",
            "beta.py": "def parse(raw):\n    return raw.lower()\n",
            "gamma.py": "from beta import parse\n\ndef consume(s):\n    return parse(s)\n",
            "delta.py": "import beta as b\n\ndef consume_alias(s):\n    return b.parse(s)\n",
        }
    )
    blast = graph.update_files({"beta.py": "def parse(raw):\n    return raw.upper()\n"})
    assert blast.ast_parse_ok == 1
    assert set(blast.impacted_files) == {"gamma.py", "delta.py"}
    assert "alpha.py" not in blast.impacted_files
    assert blast.call_graph_fan_in == 2
