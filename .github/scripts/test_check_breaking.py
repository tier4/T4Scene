"""Regression tests for check_breaking.py, run with buf on PATH.

Each case commits a change to a one-message schema released as v0.1.0 in a
scratch repository, then runs the check with a stub gh that reports labels.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECK = ROOT / ".github/scripts/check_breaking.py"
RELEASED = 'syntax = "proto3";\npackage sample;\nmessage Sample {\n  int32 a = 1;\n  int32 stable = 4;\n}\n'
RENUMBERED = RELEASED.replace("a = 1", "a = 2")
NOT_COMPILING = RENUMBERED + "message Broken {\n  int32 b = ;\n}\n"
GIT = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


class CheckBreakingTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(shutil.which("buf"), "buf must be on PATH")
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.repo = self.dir / "repo"
        (self.repo / "t4scene/proto").mkdir(parents=True)
        shutil.copy(ROOT / "buf.yaml", self.repo)
        self.commit(schema=RELEASED, changelog="# Changelog\n")
        self.git("tag", "v0.1.0")
        self.base = self.git("rev-parse", "HEAD")
        stub = self.dir / "bin/gh"
        stub.parent.mkdir()
        stub.write_text('#!/bin/sh\nprintf "%s\\n" $STUB_LABELS\n')
        stub.chmod(0o755)

    def git(self, *args):
        result = subprocess.run(
            ("git", *args), cwd=self.repo, env={**os.environ, **GIT}, check=True,
            stdout=subprocess.PIPE, text=True,
        )  # fmt: skip
        return result.stdout.strip()

    def commit(self, schema=None, changelog=None):
        if not (self.repo / ".git").exists():
            self.git("init", "-q")
        if schema is not None:
            (self.repo / "t4scene/proto/sample.proto").write_text(schema)
        if changelog is not None:
            (self.repo / "CHANGELOG.md").write_text(changelog)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")

    def check(self, labels=(), **env):
        env = {
            **os.environ,
            **GIT,
            "PATH": f"{self.dir / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "STUB_LABELS": " ".join(labels),
            "BASE_SHA": self.base,
            "PR_NUMBER": "1",
            "GITHUB_REPOSITORY": "tier4/T4Scene",
            **env,
        }
        return subprocess.run(
            (sys.executable, CHECK), cwd=self.repo, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )  # fmt: skip

    def test_a_compatible_schema_passes(self):
        self.commit(changelog="# Changelog\n\n- Unrelated.\n")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Compatible with v0.1.0.", result.stdout)

    def test_only_new_breaks_relative_to_the_base_require_approval(self):
        self.commit(schema=RENUMBERED)
        self.base = self.git("rev-parse", "HEAD")
        self.commit(changelog="Unrelated change.")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("No new incompatibilities", result.stdout)

        # A compatible addition also moves the existing diagnostic's source line.
        self.commit(schema=RENUMBERED.replace("int32 a", "int32 b = 3;\n  int32 a"))
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout)

        # Changing a second released field introduces a distinct FILE violation.
        self.commit(schema=RENUMBERED.replace("int32 stable", "string stable"))
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("FIELD_SAME_TYPE", result.stdout)

    def test_a_break_fails_without_the_label_or_the_changelog(self):
        self.commit(schema=RENUMBERED)
        self.assertEqual(self.check().returncode, 1)
        result = self.check(labels=("breaking-change",))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("CHANGELOG.md is unchanged", result.stdout)
        self.commit(changelog="# Changelog\n\n- Renumbered `a`.\n")
        self.assertEqual(self.check(labels=("documentation",)).returncode, 1)

    def test_a_labelled_and_recorded_break_passes(self):
        self.commit(schema=RENUMBERED, changelog="# Changelog\n\n- Renumbered `a`.\n")
        result = self.check(labels=("documentation", "breaking-change"))
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("::warning file=t4scene/proto/sample.proto", result.stdout)
        self.assertIn("as labelled", result.stdout)

    def test_moving_a_released_file_reports_a_break_without_a_source_path(self):
        (self.repo / "t4scene/proto/sample").mkdir()
        self.git("mv", "t4scene/proto/sample.proto", "t4scene/proto/sample/sample.proto")
        self.commit(changelog="# Changelog\n\n- Moved the schema under `sample/`.\n")
        unlabelled = self.check()
        self.assertEqual(unlabelled.returncode, 1, unlabelled.stdout)
        self.assertIn("::error::FILE_NO_DELETE", unlabelled.stdout)
        labelled = self.check(labels=("breaking-change",))
        self.assertEqual(labelled.returncode, 0, labelled.stdout)
        self.assertIn("::warning::FILE_NO_DELETE", labelled.stdout)

        self.base = self.git("rev-parse", "HEAD")
        self.commit(changelog="# Changelog\n\n- Unrelated change.\n")
        inherited = self.check()
        self.assertEqual(inherited.returncode, 0, inherited.stdout)
        self.assertIn("No new incompatibilities", inherited.stdout)

    def test_a_release_that_cannot_be_built_fails_even_when_labelled(self):
        self.commit(schema=RENUMBERED, changelog="# Changelog\n\n- Renumbered `a`.\n")
        # buf clones the release into TMPDIR; without one it cannot compare.
        result = self.check(labels=("breaking-change",), TMPDIR=str(self.dir / "missing"))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Could not build the v0.1.0 schema", result.stdout)
        self.assertNotIn("as labelled", result.stdout)

    def test_a_schema_that_does_not_compile_fails_even_when_labelled(self):
        self.commit(schema=NOT_COMPILING, changelog="# Changelog\n\n- Renumbered `a`.\n")
        result = self.check(labels=("breaking-change",))
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("could not be compared", result.stdout)
        self.assertNotIn("as labelled", result.stdout)


if __name__ == "__main__":
    unittest.main()
