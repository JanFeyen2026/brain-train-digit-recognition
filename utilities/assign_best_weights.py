from __future__ import annotations

"""
Promote the saved BEST weights into CURRENT.

Use this when:
- current/ is behaving badly
- best/ has the model you want the game/testers to use

Run from project root:

    python utilities/promote_best_to_current.py

What it does:
1. Checks that recognition/model_artifacts/best has model/scaler.
2. Archives the existing current/ folder.
3. Copies best/model.joblib -> current/model.joblib.
4. Copies best/scaler.joblib -> current/scaler.joblib.
5. Copies best/metadata.json -> current/metadata.json if present.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = PROJECT_ROOT / "recognition" / "model_artifacts"

BEST_DIR = ARTIFACT_ROOT / "best"
CURRENT_DIR = ARTIFACT_ROOT / "current"
ARCHIVE_DIR = ARTIFACT_ROOT / "manual_current_archives"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


def next_archive_dir() -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    existing = sorted(ARCHIVE_DIR.glob("current_archive_*"))
    next_num = len(existing) + 1

    stamp = datetime.now().strftime("%b_%d_%Y_%H-%M-%S")
    return ARCHIVE_DIR / f"current_archive_{next_num:03d}_{stamp}"


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def read_metadata(path: Path) -> dict:
    if not path.exists():
        return {}

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_promotion_note(archive_path: Path | None) -> None:
    note_path = CURRENT_DIR / "promotion_note.txt"

    lines = [
        "PROMOTION NOTE",
        "=" * 80,
        f"Promoted at       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Promoted from     : {BEST_DIR}",
        f"Promoted to       : {CURRENT_DIR}",
        f"Previous current  : {archive_path if archive_path else 'none'}",
        "",
        "Reason:",
        "Best weights were manually promoted to current because current was wrong or undesirable.",
        "",
    ]

    note_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    best_model = BEST_DIR / "model.joblib"
    best_scaler = BEST_DIR / "scaler.joblib"
    best_metadata = BEST_DIR / "metadata.json"

    current_model = CURRENT_DIR / "model.joblib"
    current_scaler = CURRENT_DIR / "scaler.joblib"
    current_metadata = CURRENT_DIR / "metadata.json"

    require_file(best_model)
    require_file(best_scaler)

    print("=" * 90)
    print("PROMOTING BEST WEIGHTS TO CURRENT")
    print("=" * 90)
    print(f"Best model   : {best_model}")
    print(f"Best scaler  : {best_scaler}")
    print(f"Current dir  : {CURRENT_DIR}")
    print()

    archive_path = None

    if CURRENT_DIR.exists() and any(CURRENT_DIR.iterdir()):
        archive_path = next_archive_dir()
        shutil.copytree(CURRENT_DIR, archive_path)
        print(f"Archived old current to:")
        print(f"  {archive_path}")
        print()

    CURRENT_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(best_model, current_model)
    shutil.copy2(best_scaler, current_scaler)

    if best_metadata.exists():
        metadata = read_metadata(best_metadata)
        metadata["manually_promoted_to_current"] = True
        metadata["manual_promotion_timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        metadata["manual_promotion_source"] = str(best_metadata)
        metadata["manual_previous_current_archive"] = (
            str(archive_path) if archive_path else None
        )

        current_metadata.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8",
        )
    else:
        current_metadata.write_text(
            json.dumps(
                {
                    "manually_promoted_to_current": True,
                    "manual_promotion_timestamp": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "manual_promotion_source": str(BEST_DIR),
                    "manual_previous_current_archive": (
                        str(archive_path) if archive_path else None
                    ),
                },
                indent=4,
            ),
            encoding="utf-8",
        )

    write_promotion_note(archive_path)

    print("Promotion complete.")
    print()
    print("New current files:")
    print(f"  {current_model}")
    print(f"  {current_scaler}")
    print(f"  {current_metadata}")
    print()
    print("Now run:")
    print("  python utilities\\write_weights_summary.py")
    print("=" * 90)


if __name__ == "__main__":
    main()