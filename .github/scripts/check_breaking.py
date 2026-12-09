"""Check a pull request's Protobuf schema against the latest release before its base.

A new incompatibility passes only when the pull request carries the
breaking-change label and changes CHANGELOG.md (see VERSIONING.md). Anything
else that stops the comparison fails: a release schema that cannot be built,
or a current schema that does not compile.

Run from the repository root with BASE_SHA, PR_NUMBER and GITHUB_REPOSITORY
set, buf on PATH and gh authenticated.
"""

from collections import Counter
import json
import os
import subprocess
import tempfile
from pathlib import Path

LABEL = "breaking-change"
MODULE = "t4scene/proto"
ANNOTATED = 100  # buf's exit status when it reports file annotations


def run(*args, check=False):
    return subprocess.run(args, check=check, stdout=subprocess.PIPE, text=True)


def main():
    base, pr, repo = (os.environ[k] for k in ("BASE_SHA", "PR_NUMBER", "GITHUB_REPOSITORY"))
    release = run(
        "git", "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", base, check=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as work:
        baseline = Path(work) / "release.binpb"
        # Build the release schema on its own: failing to fetch or compile it says
        # nothing about compatibility, so it must never reach the label exception.
        if run("buf", "build", f".git#tag={release},subdir={MODULE}", "-o", baseline).returncode:
            raise SystemExit(f"::error::Could not build the {release} schema to compare against.")
        found = breaking_changes(".", baseline, release)
        if not found:
            print(f"Compatible with {release}.")
            return
        inherited = breaking_changes(f".git#ref={base}", baseline, release)

    # Line numbers can shift while the same released declaration remains broken.
    def key(a):
        return a.get("path"), a["type"], a["message"]

    remaining = Counter(map(key, inherited))
    introduced = []
    for a in found:
        diagnostic = key(a)
        if remaining[diagnostic]:
            remaining[diagnostic] -= 1
        else:
            introduced.append(a)
    if not introduced:
        print(f"No new incompatibilities with {release} relative to the PR base.")
        return

    labels = run("gh", "api", f"repos/{repo}/issues/{pr}/labels", "--jq", ".[].name", check=True)
    labelled = LABEL in labels.stdout.splitlines()
    changelog = run("git", "diff", "--quiet", base, "HEAD", "--", "CHANGELOG.md").returncode
    if changelog not in (0, 1):
        raise SystemExit("::error::Could not compare CHANGELOG.md with the base.")
    report(introduced, "warning" if labelled and changelog else "error")
    if not labelled:
        raise SystemExit(
            f"::error::Incompatible with {release}. If this is intended, label the pull request "
            f"{LABEL} and record the change and its migration in CHANGELOG.md (see VERSIONING.md)."
        )
    if not changelog:
        raise SystemExit(
            f"::error::Labelled {LABEL}, but CHANGELOG.md is unchanged: "
            "record the change and its migration."
        )
    print(f"::warning::Incompatible with {release}, as labelled; CHANGELOG.md records the change.")


def breaking_changes(source, baseline, release):
    result = run(
        "buf", "breaking", source, "--config", "buf.yaml", "--against", baseline,
        "--error-format", "json",
    )  # fmt: skip
    if result.returncode == 0:
        return []
    if result.returncode != ANNOTATED:
        raise SystemExit(
            f"::error::The comparison of {source} with {release} failed (buf exit {result.returncode})."
        )
    # Compile errors share buf's exit code for breaking rules. Never discount them.
    rules = run(
        "buf", "config", "ls-breaking-rules", "--configured-only", "--format", "json", check=True
    )
    rules = {json.loads(line)["id"] for line in rules.stdout.splitlines()}
    found = [json.loads(line) for line in result.stdout.splitlines()]
    if not found or any(a["type"] not in rules for a in found):
        report(found, "error")
        raise SystemExit(f"::error::The schema at {source} could not be compared with {release}.")
    return found


def report(annotations, level):
    for a in annotations:
        # Buf has no source location to report for a removed file.
        location = ""
        if path := a.get("path"):
            location = f" file={path}"
            if line := a.get("start_line"):
                location += f",line={line}"
            if column := a.get("start_column"):
                location += f",col={column}"
        print(f"::{level}{location}::{a['type']}: {a['message']}")


if __name__ == "__main__":
    main()
