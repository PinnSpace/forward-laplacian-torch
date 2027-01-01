"""Print the fltorch guides from the checkout or installed distribution."""

import argparse
import sys
from importlib.metadata import distribution
from pathlib import Path

FILES = {"agents": "AGENTS.md", "tuning": "TUNING_GUIDE.md", "limits": "LIMITATIONS.md"}
PACKAGE = "forward-laplacian-torch"


def guide_path(topic):
    name = FILES[topic]
    root = Path(__file__).resolve().parent.parent
    if (root / "pyproject.toml").is_file() and (root / name).is_file():
        return root / name
    suffix = Path("share", PACKAGE, name)
    for entry in distribution(PACKAGE).files or ():
        if entry.parts[-3:] == suffix.parts and entry.locate().is_file():
            return entry.locate()
    # pip --target relocates the data directory after recording the installed paths.
    if (root / suffix).is_file():
        return root / suffix
    raise FileNotFoundError(f"Missing {name}. See https://github.com/PinnSpace/{PACKAGE}/blob/main/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", choices=FILES, nargs="?", default="agents")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(guide_path(args.topic).read_text(encoding="utf-8-sig"), end="")


if __name__ == "__main__":
    main()
