"""Tests for cached incremental AST call-graph, broken-syntax resilience, and diff splitting."""

from __future__ import annotations

import sys
from pathlib import Path

from foresight.ast_graph import ASTCallGraph
from foresight.features import compute_thrash_ratio, is_test_file, split_source_and_test_diff

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from extract_features import _TEST_CMD_RE, _parse_obs_telemetry  # noqa: E402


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


def test_parse_obs_telemetry_reframe_with_ansi() -> None:
    action = "./bin/reframe -c unittests/resources/checks_unlisted/fixtures_simple.py -n ^TestA -r"
    obs = (
        "[ReFrame Setup]\n"
        "  version:           4.2.1\n"
        "[==========] Running 2 check(s)\n"
        "[ \x1b[32m PASSED \x1b[0m ] Ran 2/2 test case(s) from 2 check(s) (0 failure(s), 0 skipped, 0 aborted)\n"
    )
    exit_code, passed, failed, stderr_text, tests_ran = _parse_obs_telemetry(action, obs)
    assert tests_ran == 1
    assert passed == 2
    assert failed == 0
    assert exit_code == 0
    assert stderr_text == ""


def test_parse_obs_telemetry_nosetests() -> None:
    assert _TEST_CMD_RE.search("```\nnosetests\n```")
    action = "Now let's run the test suite.\n\n```\nnosetests\n```"
    obs = (
        "......SSSSSS...E.....................SS..........................SSSSSSSS\n"
        "======================================================================\n"
        "ERROR: duecredit.tests.test_cmdline.test_summary_filtering\n"
        "----------------------------------------------------------------------\n"
        "Ran 73 tests in 0.642s\n\n"
        "FAILED (SKIP=16, errors=1)\n"
    )
    exit_code, passed, failed, stderr_text, tests_ran = _parse_obs_telemetry(action, obs)
    assert tests_ran == 1
    assert passed == 72
    assert failed == 1
    assert exit_code == 1
    assert "ERROR:" in stderr_text

    # nosetests invocation without summary line (e.g., silent pass)
    ec2, p2, f2, err2, tr2 = _parse_obs_telemetry("nosetests tests/test_ok.py", "OK\n")
    assert tr2 == 1
    assert p2 == 1
    assert f2 == 0
    assert ec2 == 0
    assert err2 == ""


def test_parse_obs_telemetry_explicit_test_passed() -> None:
    action = "```\npython test_vdj.py\n```"
    obs = (
        "Test passed: Duplicate paths were correctly handled.\n\n"
        "(Open file: /igseq/test_vdj.py)\n(Current directory: /igseq)\nbash-$"
    )
    exit_code, passed, failed, stderr_text, tests_ran = _parse_obs_telemetry(action, obs)
    assert tests_ran == 1
    assert passed == 1
    assert failed == 0
    assert exit_code == 0
    assert stderr_text == ""

    action2 = "```\npython test_field_names.py\n```"
    obs2 = (
        "All tests passed successfully\n\n"
        "(Open file: /itemadapter/itemadapter/adapter.py)\n"
        "(Current directory: /itemadapter)\nbash-$"
    )
    ec2, p2, f2, err2, tr2 = _parse_obs_telemetry(action2, obs2)
    assert tr2 == 1
    assert p2 == 1
    assert f2 == 0
    assert ec2 == 0
    assert err2 == ""


def test_parse_obs_telemetry_standalone_and_truncated_pytest_assertion_error() -> None:
    action_script = "```\npython test_parse_vdj_paths.py\n```"
    obs_script = (
        "Traceback (most recent call last):\n"
        '  File "/igseq/test_parse_vdj_paths.py", line 15, in <module>\n'
        "    test_parse_vdj_paths()\n"
        '  File "/igseq/test_parse_vdj_paths.py", line 13, in test_parse_vdj_paths\n'
        '    assert len(set(paths)) == len(result)\n'
        "AssertionError\n\n"
        "(Open file: /igseq/test_parse_vdj_paths.py)\n"
    )
    ec, p, f, err, tr = _parse_obs_telemetry(action_script, obs_script)
    assert tr == 1
    assert p == 0
    assert f == 1
    assert ec == 1
    assert "AssertionError" in err

    action_pytest = "```\npytest tests/test_cognitive_complexity.py\n```"
    obs_pytest = (
        "============================= test session starts ==============================\n"
        "    def test_simple_if_serial_heterogenious_condition_complexity():\n"
        ">       assert get_code_snippet_compexity(\"\"\"\n"
        "        def f(a, b):\n"
        "            if a and b or True:  # +3\n"
        "                return 1\n"
        "        \"\"\") == 3\n"
        "E       AssertionError: assert 4 == 3\n"
        "E        +  where 4 = get_code_snippet_compexity(...)\n"
    )
    ec2, p2, f2, err2, tr2 = _parse_obs_telemetry(action_pytest, obs_pytest)
    assert tr2 == 1
    assert p2 == 0
    assert f2 == 1
    assert ec2 == 1
    assert "AssertionError:" in err2


def test_parse_obs_telemetry_ignores_file_viewer_and_search() -> None:
    action_open = 'edit 10:12\n    print("Test passed: No duplicate paths found.")\nend_of_edit'
    obs_viewer = (
        "[File: /igseq/igseq/test_parse_vdj_paths.py (17 lines total)]\n"
        "1:from vdj import parse_vdj_paths\n"
        "10:if not duplicate_paths:\n"
        '11:    print("Test passed: No duplicate paths found.")\n'
    )
    ec, p, f, err, tr = _parse_obs_telemetry(action_open, obs_viewer)
    assert tr == 0
    assert p == 0
    assert f == 0
    assert ec == 0
    assert err == ""

    # Edit syntax-error preview containing [File: and All tests passed must also not count as a test run
    obs_edit_err = (
        "Your proposed edit has introduced new syntax error(s).\n\n"
        "ERRORS:\n- E999 IndentationError: unexpected indent\n\n"
        "[File: /itemadapter/test_field_names.py (20 lines total)]\n"
        '20:print("All tests passed successfully")\n'
    )
    ec2, p2, f2, err2, tr2 = _parse_obs_telemetry("edit 1:2\nimport pytest\nend_of_edit", obs_edit_err)
    assert tr2 == 0
    assert p2 == 0
    assert f2 == 0

    # Searching for AssertionError is not a test failure
    ec3, p3, f3, err3, tr3 = _parse_obs_telemetry(
        'search_dir "AssertionError" sqllineage',
        'No matches found for "AssertionError" in /sqllineage/sqllineage\n',
    )
    assert tr3 == 0
    assert p3 == 0
    assert f3 == 0
