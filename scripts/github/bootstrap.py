"""Create GitHub labels, milestones M1-M6 and issues T01-T28 from ``tasks.yaml``.

One-off project bootstrap (acceptance criterion of T01). Uses the ``gh`` CLI, so
it runs with the permissions of whoever is logged in with ``gh auth login``.

The script is idempotent: labels are updated in place, and milestones and issues
that already exist (matched by title) are skipped, so it is safe to re-run.
``--dry-run`` works offline and does not check what already exists.
Issues are created in task order - on a fresh repository T01 becomes #1, T02
becomes #2 and so on.

Usage::

    uv run python scripts/github/bootstrap.py --dry-run
    uv run python scripts/github/bootstrap.py \
        --assignee julian=<login> --assignee franek=<login> --assignee kacper=<login>
    uv run python scripts/github/bootstrap.py --protect-main
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import yaml

TASKS_FILE = Path(__file__).with_name("tasks.yaml")
WEEKDAYS_PL = ("pn", "wt", "śr", "czw", "pt", "sb", "nd")
OWNER_NAMES = {"julian": "Julian", "franek": "Franek", "kacper": "Kacper"}


def gh(*args: str, stdin: str | None = None) -> str:
    """Run a ``gh`` command and return its stdout.

    Args:
        *args: Arguments passed to ``gh``.
        stdin: Optional text sent to the command's standard input.

    Returns:
        The command's standard output.

    Raises:
        SystemExit: If ``gh`` exits with a non-zero status.
    """
    result = subprocess.run(
        ["gh", *args], input=stdin, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise SystemExit(f"gh {' '.join(args[:3])} failed:\n{result.stderr.strip()}")
    return result.stdout


def format_due(iso_date: str) -> str:
    """Format ``2026-12-06`` as ``06.12.2026 (nd)``."""
    day = date.fromisoformat(iso_date)
    return f"{day:%d.%m.%Y} ({WEEKDAYS_PL[day.weekday()]})"


def issue_title(task: dict[str, Any]) -> str:
    """Return the issue title with the owner, e.g. ``T04 · CI ... (Franek)``.

    The owner's name is part of the title so that it is visible in the issue
    list even before everyone has been added to the repository and assigned.
    """
    if set(task["owners"]) == set(OWNER_NAMES):
        owners = "Wszyscy"
    else:
        owners = ", ".join(OWNER_NAMES[owner] for owner in task["owners"])
    return f"{task['id']} · {task['title']} ({owners})"


def issue_labels(task: dict[str, Any]) -> list[str]:
    """Return the labels for a task: one per owner plus the critical-path flag."""
    labels = [f"owner:{owner}" for owner in task["owners"]]
    if task["critical"]:
        labels.append("critical-path")
    return labels


def issue_body(task: dict[str, Any], milestone_title: str, repo: str) -> str:
    """Render the Markdown body of a task issue.

    Args:
        task: One entry of ``tasks`` from ``tasks.yaml``.
        milestone_title: Title of the milestone the task belongs to.
        repo: Repository as ``owner/name``, used to link CONTRIBUTING.md.

    Returns:
        The issue body with metadata, description and the acceptance checklist.
    """
    owners = ", ".join(OWNER_NAMES[owner] for owner in task["owners"])
    if task.get("owner_note"):
        owners += f" ({task['owner_note']})"
    blocked_by = ", ".join(task["blocked_by"]) or "—"
    blocks = ", ".join(task["blocks"]) or "—"
    lines = [
        f"**Owner:** {owners} · **Termin:** {format_due(task['due'])} "
        f"· **Milestone:** {milestone_title}",
        f"**Blokowany przez:** {blocked_by} · **Blokuje:** {blocks}",
    ]
    if task["critical"]:
        lines.append("★ **Ścieżka krytyczna** – opóźnienie przesuwa code freeze.")
    lines += ["", task["description"], "", "## Acceptance criteria", ""]
    lines += [f"- [ ] {criterion}" for criterion in task["acceptance"]]
    lines += [
        "",
        "---",
        "Definition of Done i konwencje: "
        f"[CONTRIBUTING.md](https://github.com/{repo}/blob/main/CONTRIBUTING.md).",
    ]
    return "\n".join(lines)


def sync_labels(repo: str, labels: list[dict[str, str]], dry_run: bool) -> None:
    """Create or update the project labels."""
    for label in labels:
        print(f"label      {label['name']}")
        if not dry_run:
            gh(
                "label",
                "create",
                label["name"],
                "--repo",
                repo,
                "--color",
                label["color"],
                "--description",
                label["description"],
                "--force",
            )


def sync_milestones(repo: str, milestones: list[dict[str, str]], dry_run: bool) -> None:
    """Create the milestones that do not exist yet (matched by title)."""
    existing = set()
    if not dry_run:
        listing = gh("api", "-X", "GET", f"repos/{repo}/milestones", "-f", "state=all")
        existing = {item["title"] for item in json.loads(listing)}
    for milestone in milestones:
        if milestone["title"] in existing:
            print(f"milestone  {milestone['title']} (exists, skipped)")
            continue
        print(f"milestone  {milestone['title']} (due {milestone['due']})")
        if not dry_run:
            gh(
                "api",
                f"repos/{repo}/milestones",
                "-f",
                f"title={milestone['title']}",
                "-f",
                f"description={milestone['description']}",
                "-f",
                f"due_on={milestone['due']}T12:00:00Z",
            )


def sync_issues(
    repo: str, plan: dict[str, Any], assignees: dict[str, str], dry_run: bool
) -> None:
    """Create one issue per task, in task order, skipping existing titles.

    Args:
        repo: Repository as ``owner/name``.
        plan: Parsed ``tasks.yaml``.
        assignees: Mapping of owner key (``julian``) to GitHub login.
        dry_run: Print what would be created without calling GitHub.
    """
    milestone_titles = {m["key"]: m["title"] for m in plan["milestones"]}
    existing = set()
    if not dry_run:
        listing = gh(
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "all",
            "--limit",
            "500",
            "--json",
            "title",
        )
        existing = {item["title"] for item in json.loads(listing)}
    for task in sorted(plan["tasks"], key=lambda item: item["id"]):
        title = issue_title(task)
        if title in existing:
            print(f"issue      {title} (exists, skipped)")
            continue
        milestone = milestone_titles[task["milestone"]]
        print(f"issue      {title} -> {milestone}")
        if dry_run:
            continue
        command = [
            "issue",
            "create",
            "--repo",
            repo,
            "--title",
            title,
            "--body-file",
            "-",
            "--milestone",
            milestone,
        ]
        for label in issue_labels(task):
            command += ["--label", label]
        for owner in task["owners"]:
            if owner in assignees:
                command += ["--assignee", assignees[owner]]
        gh(*command, stdin=issue_body(task, milestone, repo))


def protect_main(repo: str, dry_run: bool) -> None:
    """Protect ``main``: changes only through a pull request with one approval.

    The required CI status check is added later, together with the workflow (T04).
    """
    print("protection main: pull request + 1 approval, also for admins")
    if dry_run:
        return
    rules = {
        "required_status_checks": None,
        "enforce_admins": True,
        "required_pull_request_reviews": {"required_approving_review_count": 1},
        "restrictions": None,
    }
    gh(
        "api",
        "-X",
        "PUT",
        f"repos/{repo}/branches/main/protection",
        "--input",
        "-",
        stdin=json.dumps(rules),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--repo", help="owner/name; defaults to the current repo")
    parser.add_argument(
        "--assignee",
        action="append",
        default=[],
        metavar="OWNER=LOGIN",
        help="map an owner (julian, franek, kacper) to a GitHub login; repeatable",
    )
    parser.add_argument(
        "--protect-main",
        action="store_true",
        help="only set branch protection on main (skips labels/milestones/issues)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="offline preview of everything a fresh repository would get",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: sync labels, milestones and issues, or protect ``main``."""
    args = parse_args()
    repo = args.repo
    if not repo and args.dry_run:
        repo = "<owner>/<repo>"
    elif not repo:
        repo = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
    repo = repo.strip()
    print(f"repository {repo}{' (dry run)' if args.dry_run else ''}")

    if args.protect_main:
        protect_main(repo, args.dry_run)
        return

    assignees = dict(pair.split("=", maxsplit=1) for pair in args.assignee)
    unknown = set(assignees) - set(OWNER_NAMES)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise SystemExit(f"Unknown owner(s) in --assignee: {names}")

    plan = yaml.safe_load(TASKS_FILE.read_text(encoding="utf-8"))
    sync_labels(repo, plan["labels"], args.dry_run)
    sync_milestones(repo, plan["milestones"], args.dry_run)
    sync_issues(repo, plan, assignees, args.dry_run)


if __name__ == "__main__":
    main()
