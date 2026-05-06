from __future__ import annotations

"""
Fix imports after restructuring Digit Project.

Run from project root:

    python utilities/fix_imports_after_restructure.py

This updates old imports:

    from recognition.core...
    from recognition.datasets...
    from recognition.app...
    from recognition.API...

into:

    from recognition.core...
    from recognition.datasets...
    from recognition.app...
    from recognition.API...
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SKIP_PARTS = {
    ".venv",
    "__pycache__",
    ".ipynb_checkpoints",
    "model_artifacts",
    "reports",
}

REPLACEMENTS = {
    "from recognition.core.": "from recognition.core.",
    "import recognition.core.": "import recognition.core.",

    "from recognition.datasets.": "from recognition.datasets.",
    "import recognition.datasets.": "import recognition.datasets.",

    "from recognition.app.": "from recognition.app.",
    "import recognition.app.": "import recognition.app.",

    "from recognition.API.": "from recognition.API.",
    "import recognition.API.": "import recognition.API.",
}


def should_skip(path: Path) -> bool:
    return any(part in SKIP_PARTS for part in path.parts)


def fix_file(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    updated = original

    for old, new in REPLACEMENTS.items():
        updated = updated.replace(old, new)

    if updated != original:
        path.write_text(updated, encoding="utf-8")
        return True

    return False


def main() -> None:
    print("=" * 90)
    print("FIXING IMPORTS AFTER RESTRUCTURE")
    print("=" * 90)
    print("Project root:", PROJECT_ROOT)
    print()

    changed_files: list[Path] = []

    for path in PROJECT_ROOT.rglob("*.py"):
        if should_skip(path):
            continue

        if fix_file(path):
            changed_files.append(path)

    print("Changed files:")
    if changed_files:
        for path in changed_files:
            print(" -", path.relative_to(PROJECT_ROOT))
    else:
        print(" - none")

    print()
    print("Total changed:", len(changed_files))

    print()
    print("=" * 90)
    print("NEXT CHECK")
    print("=" * 90)
    print("Run this PowerShell check:")
    print()
    print(
        'Get-ChildItem -Recurse -Include *.py | '
        'Select-String -Pattern "from core\\\\.|import core\\\\.|from datasets\\\\.|import datasets\\\\.|from app\\\\.|import app\\\\.|from API\\\\.|import API\\\\." | '
        'Select-Object Path,LineNumber,Line'
    )


if __name__ == "__main__":
    main()