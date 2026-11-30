#!/usr/bin/env python
"""
Copy shared course helpers into every Week-NN/ folder, so that each notebook can import
the file that sits next to it (`from course_style import apply_course_style`).

    python shared/sync_shared.py           # write/refresh the weekly copies
    python shared/sync_shared.py --check   # exit 1 if any copy is missing or differs

Edit only the files in shared/; weekly copies carry a "generated" header and are overwritten.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared"
FILES = ["course_style.py"]
HEADER = ("# GENERATED from shared/{name} by shared/sync_shared.py -- do not edit this copy.\n"
          "# Edit shared/{name}, then run: python shared/sync_shared.py\n")


def week_dirs():
    return sorted(p for p in ROOT.glob("Week-[0-9][0-9]") if p.is_dir())


def expected(name):
    return HEADER.format(name=name) + (SHARED / name).read_text()


def main(check=False):
    stale = []
    for name in FILES:
        text = expected(name)
        for week in week_dirs():
            target = week / name
            current = target.read_text() if target.exists() else None
            if current == text:
                continue
            if check:
                stale.append(str(target.relative_to(ROOT)))
            else:
                target.write_text(text)
                print(f"wrote {target.relative_to(ROOT)}")
    if check:
        if stale:
            print("out of date:", *stale, sep="\n  ")
            return 1
        print("all weekly copies match shared/")
    return 0


if __name__ == "__main__":
    sys.exit(main(check="--check" in sys.argv))
