#!/usr/bin/env python3
"""Bump Android app version, build signed APK, and publish a GitHub Release via gh CLI."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANDROID_DIR = ROOT / "android"
VERSION_FILE = ANDROID_DIR / "version.properties"


def read_version() -> tuple[int, str]:
    props: dict[str, str] = {}
    for line in VERSION_FILE.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return int(props["VERSION_CODE"]), props["VERSION_NAME"]


def write_version(code: int, name: str) -> None:
    VERSION_FILE.write_text(
        f"VERSION_CODE={code}\nVERSION_NAME={name}\n",
        encoding="utf-8",
    )


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Semantic version without v prefix, e.g. 1.0.1")
    parser.add_argument("--notes", default="Improved pothole detection and app updates.", help="Release notes")
    parser.add_argument("--no-push", action="store_true", help="Build APK without pushing git tag or GitHub release")
    args = parser.parse_args()

    old_code, old_name = read_version()
    new_code = old_code + 1
    new_name = args.version.lstrip("v")
    tag = f"v{new_name}"
    print(f"Bumping version: {old_name} ({old_code}) -> {new_name} ({new_code})")
    write_version(new_code, new_name)

    gradlew = ANDROID_DIR / ("gradlew.bat" if sys.platform.startswith("win") else "gradlew")
    run([str(gradlew), ":app:assembleRelease", "--no-daemon"], cwd=ANDROID_DIR)

    apk_src = ANDROID_DIR / "app" / "build" / "outputs" / "apk" / "release" / "app-release.apk"
    if not apk_src.is_file():
        raise SystemExit(f"Release APK not found at {apk_src}")

    staged_apk = ANDROID_DIR / "app" / "build" / "outputs" / "apk" / "release" / "roadsense-pothole.apk"
    shutil.copy2(apk_src, staged_apk)
    print(f"Signed APK ready: {staged_apk} ({staged_apk.stat().st_size / 1e6:.2f} MB)")

    if args.no_push:
        return

    run(["git", "add", "android/version.properties"])
    run(["git", "commit", "-m", f"Release RoadSense Pothole {tag}"])
    run(["git", "push", "origin", "HEAD"])
    run(["git", "tag", tag])
    run(["git", "push", "origin", tag])
    run(
        [
            "gh",
            "release",
            "create",
            tag,
            str(staged_apk),
            "--title",
            f"RoadSense Pothole {tag}",
            "--notes",
            args.notes,
        ]
    )
    print(f"Published GitHub release {tag}! Phones running the app will detect it automatically.")


if __name__ == "__main__":
    main()
