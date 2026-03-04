"""
patch_paths.py
==============
Run this ONCE inside your Equilend_project folder to fix all file paths.

Usage:
    python patch_paths.py
"""

import re
from pathlib import Path

CSV_NAME = "accepted_2007_to_2018Q4.csv"

FIXES = {
    "data_ingestion.py": [
        (
            'data_path = sys.argv[1] if len(sys.argv) > 1 else "data/lending_club.csv"',
            f'data_path = sys.argv[1] if len(sys.argv) > 1 else "{CSV_NAME}"',
        ),
        (
            "skiprows=1,        # skip the descriptive first row if present",
            "skiprows=0,",
        ),
    ],
    "cleaning_preprocessing.py": [
        (
            'data_path = sys.argv[1] if len(sys.argv) > 1 else "data/lending_club.csv"',
            f'data_path = sys.argv[1] if len(sys.argv) > 1 else "{CSV_NAME}"',
        ),
    ],
    "training_testing.py": [
        (
            'data_path = sys.argv[1] if len(sys.argv) > 1 else "data/lending_club.csv"',
            f'data_path = sys.argv[1] if len(sys.argv) > 1 else "{CSV_NAME}"',
        ),
    ],
}

def patch():
    project_dir = Path(__file__).parent
    for filename, replacements in FIXES.items():
        filepath = project_dir / filename
        if not filepath.exists():
            print(f"  SKIP (not found): {filename}")
            continue
        content = filepath.read_text(encoding="utf-8")
        changed = False
        for old, new in replacements:
            if old in content:
                content = content.replace(old, new)
                changed = True
                print(f"  PATCHED  {filename}: ...{new.strip()[:60]}...")
            else:
                print(f"  ALREADY OK or NOT FOUND in {filename}: {old[:50]}...")
        if changed:
            filepath.write_text(content, encoding="utf-8")
    print("\nAll done. Now run:  python data_ingestion.py")

if __name__ == "__main__":
    patch()