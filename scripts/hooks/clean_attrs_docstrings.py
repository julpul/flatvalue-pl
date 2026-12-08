"""Strip redundant ``Attributes:`` sections from Google-style docstrings.

Pre-commit hook (see ``.pre-commit-config.yaml``). Dataclass field names are
self-explanatory, so the ``Attributes:`` block is noise in docstrings
(review feedback on T02). Touched files are rewritten in place and re-staged.
"""

import re
import subprocess
import sys
from pathlib import Path

_ATTRS_HEADER = re.compile(r"^(\s*)Attributes:\s*$")


def _strip_attrs_sections(lines: list[str]) -> tuple[list[str], int]:
    """Remove every ``Attributes:`` docstring section from source lines.

    Args:
        lines: source code split into lines without line endings.

    Returns:
        tuple[list[str], int]: the cleaned lines and the number of removed
        sections.
    """
    out: list[str] = []
    removed = 0
    i = 0
    while i < len(lines):
        match = _ATTRS_HEADER.match(lines[i])
        if match is None:
            out.append(lines[i])
            i += 1
            continue
        indent = len(match.group(1))
        removed += 1
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.strip():
                if len(line) - len(line.lstrip()) <= indent:
                    break
                i += 1
                continue
            lookahead = i + 1
            while lookahead < len(lines) and not lines[lookahead].strip():
                lookahead += 1
            deeper = (
                lookahead < len(lines)
                and len(lines[lookahead]) - len(lines[lookahead].lstrip()) > indent
            )
            if deeper:
                i = lookahead
                continue
            break
        if out and out[-1].strip() == "":
            out.pop()
        if out:
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip() == '"""':
                last = out[-1].rstrip()
                opens_doc = last.lstrip().startswith('"""')
                if opens_doc and not last.endswith('"""'):
                    out[-1] = last + '"""'
                    i = j + 1
    return out, removed


def clean_file(path: Path) -> int:
    """Strip ``Attributes:`` sections from one Python file, in place.

    Args:
        path: path of the file to clean.

    Returns:
        int: number of removed sections (0 means the file is untouched).
    """
    source = path.read_text(encoding="utf-8")
    cleaned, removed = _strip_attrs_sections(source.splitlines())
    if removed:
        path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        subprocess.run(["git", "add", str(path)], check=True)
    return removed


def main() -> int:
    """Run the cleaner over the files passed as arguments.

    Returns:
        int: process exit code (always 0; the hook fixes files in place).
    """
    total = 0
    for name in sys.argv[1:]:
        path = Path(name)
        if path.suffix != ".py":
            continue
        removed = clean_file(path)
        if removed:
            total += removed
            print(f"clean-attrs-docstrings: removed {removed} section(s) from {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
