#!/usr/bin/env python3
"""Helpers for the release workflows.

Each subcommand is documented with where it runs and what it reads and writes.
Run ``python scripts/ci.py --help`` for the list.

Commands that produce values for later workflow steps append ``name=value``
lines to ``$GITHUB_OUTPUT`` and also print them, so a run's log shows what was
decided.  Failures are reported with a ``::error::`` annotation and a non-zero
exit, which surfaces on the run summary rather than only in the log.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from packaging.version import InvalidVersion, Version

PYPROJECT = Path("pyproject.toml")
CHANGELOG = Path("CHANGELOG.md")

#: A released section, e.g. "## 4.18.0 (2026-08-19)".
RELEASE_HEADING = re.compile(r"^##\s+(?P<version>\S+)\s+\((?P<date>\d{4}-\d{2}-\d{2})\)\s*$")

#: A development build version, e.g. 4.25.0.dev42.  Deliberately narrow: it is
#: the only shape publish-dev.yml will upload.
DEV_VERSION = re.compile(r"\d+\.\d+\.\d+\.dev\d+")

#: The section entries accumulate in between releases.
UNRELEASED_HEADING = re.compile(r"^##\s+Unreleased\s*$", re.IGNORECASE)

#: The placeholder version of deprecations not yet released (see pyquil/_deprecation.py).
PENDING_DEPRECATION = "PENDING_DEPRECATION_RELEASE"

#: The files in which a release must have replaced the placeholder: the package's
#: Python sources and the documentation's pages.
PENDING_DEPRECATION_SCOPE = {
    Path("pyquil"): (".py", ".pyi"),
    Path("docs"): (".rst", ".md", ".ipynb"),
}

#: The placeholder's own definition, the one reference that stays.
PENDING_DEPRECATION_DEFINITION = Path("pyquil/_deprecation.py")


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


class CIError(Exception):
    """A condition the workflow should stop on, reported as a GitHub annotation."""


def emit(**outputs: object) -> None:
    """Append outputs to $GITHUB_OUTPUT, and print them for the run log."""
    lines = [f"{name.replace('_', '-')}={value}" for name, value in outputs.items()]
    for line in lines:
        print(line)
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def parse_version(raw_pyproject_toml: bytes | str) -> Version:
    """The version declared in the given pyproject.toml contents."""
    text = raw_pyproject_toml.decode("utf-8") if isinstance(raw_pyproject_toml, bytes) else raw_pyproject_toml
    data = tomllib.loads(text)
    declared = data.get("project", {}).get("version") or data.get("tool", {}).get("poetry", {}).get("version")
    if not declared:
        raise CIError(f"no version declared in {PYPROJECT}")
    try:
        return Version(declared)
    except InvalidVersion as error:
        raise CIError(f"{declared!r} in {PYPROJECT} is not a valid PEP 440 version") from error


def committed_version() -> Version:
    """The version in the working tree's pyproject.toml."""
    if not PYPROJECT.is_file():
        raise CIError(f"{PYPROJECT} not found; run this from the repository root")
    return parse_version(PYPROJECT.read_bytes())


def release_exists(version: Version) -> bool:
    """Whether a GitHub release already exists for this version.

    This, rather than the git tag, is the "already released" signal.  A tag with
    no release behind it is a release that failed part way through, and should
    be resumable; gating on the tag would instead wedge it permanently.
    """
    try:
        probe = subprocess.run(["gh", "release", "view", f"v{version}"], capture_output=True)
    except FileNotFoundError as error:  # pragma: no cover - gh is present on GitHub runners
        raise CIError("gh is required to check whether this version has already been released") from error
    # A non-zero exit means "no such release", but also covers transient failures.
    # Erring towards "not released" is the safe direction: every step that follows
    # skips work it has already done, so at worst the release resumes.
    return probe.returncode == 0


@dataclass(frozen=True)
class Release:
    """Whether the committed version still needs releasing, and which version."""

    is_release: bool
    version: Version | None = None

    @property
    def is_prerelease(self) -> bool:
        return bool(self.version and self.version.is_prerelease)


# --------------------------------------------------------------------------- #
# detect-release
# --------------------------------------------------------------------------- #


def detect_release(already_released: Callable[[Version], bool] = release_exists) -> tuple[Release, str]:
    """Decide whether the committed version still needs releasing, with a reason.

    The question is about state, not about what a particular commit did: a version
    is released or it is not. That makes every push to master self-correcting --
    a fix for a release that failed part way completes it -- and leaves a
    dependency bump that happens to touch pyproject.toml a no-op.
    """
    version = committed_version()
    if version.is_devrelease:
        raise CIError(f"{version} is a development version and must never be committed to master")
    if already_released(version):
        return Release(is_release=False), f"v{version} has already been released"
    return Release(is_release=True, version=version), f"v{version} has not been released yet"


def command_detect_release(args: argparse.Namespace) -> None:
    """Decide which version to release, if any.

    Invoked by: publish.yml, job `version`.
    Requires:   $GH_TOKEN, to ask whether the release already exists.
    Outputs:    is-release (true/false), version, is-prerelease (true/false).

    With no argument, releases the version in pyproject.toml when it has no
    GitHub release yet: an ordinary push is a no-op, and a release that failed
    part way is finished by the next push. With --version, takes that version at
    face value, for re-publishing a release that already exists.
    """
    if args.version:
        try:
            version = Version(args.version)
        except InvalidVersion as error:
            raise CIError(f"{args.version!r} is not a valid PEP 440 version") from error
        release, reason = Release(is_release=True, version=version), f"re-publishing v{version}"
    else:
        release, reason = detect_release()
    print(reason)
    emit(
        is_release=str(release.is_release).lower(),
        version=str(release.version or ""),
        is_prerelease=str(release.is_prerelease).lower(),
    )


# --------------------------------------------------------------------------- #
# release-notes
# --------------------------------------------------------------------------- #


def changelog_sections(lines: list[str]) -> list[tuple[str | None, list[str]]]:
    """Split the changelog into (version, body) pairs; None is Unreleased."""
    found: list[tuple[str | None, list[str]]] = []
    current: tuple[str | None, list[str]] | None = None

    for line in lines:
        if UNRELEASED_HEADING.match(line):
            current = (None, [])
            found.append(current)
        elif match := RELEASE_HEADING.match(line):
            current = (match["version"], [])
            found.append(current)
        elif line.startswith("## "):
            # An unrecognised level-two heading ends the previous section rather
            # than silently accumulating into it.
            current = None
        elif current is not None:
            current[1].append(line)

    return found


def prerelease_sections(sections: list[tuple[str | None, list[str]]], version: Version) -> list[str]:
    """Headings for prereleases of a final version, e.g. 4.19.0rc1 under 4.19.0."""
    found = []
    for declared, _ in sections:
        if declared is None:
            continue
        try:
            parsed = Version(declared)
        except InvalidVersion:
            continue
        if parsed.is_prerelease and parsed.base_version == version.base_version:
            found.append(declared)
    return found


def release_notes(version: Version) -> str:
    """The changelog body to publish as the release notes for a version."""
    if not CHANGELOG.is_file():
        raise CIError(f"{CHANGELOG} not found; run this from the repository root")

    sections = changelog_sections(CHANGELOG.read_text(encoding="utf-8").splitlines())

    # A release candidate bumps the version and leaves its entries under
    # "Unreleased". If one renamed the heading instead, those entries are stranded
    # under a version that was never really released, and the final release notes
    # would silently omit them -- so refuse rather than publish a partial release.
    if not version.is_prerelease:
        if stranded := prerelease_sections(sections, version):
            raise CIError(
                f"{CHANGELOG} still has a section for {', '.join(stranded)}, whose entries would be "
                f"left out of the {version} release notes. Merge them into the {version} section and "
                f"delete the prerelease heading(s)."
            )

    body: list[str] | None = None
    for declared, lines in sections:
        if declared is None:
            continue
        try:
            if Version(declared) == version:
                body = lines
                break
        except InvalidVersion:
            continue

    # A prerelease has no section of its own: an rc bumps the version and leaves
    # the entries where they are, to be renamed by the final release.
    if body is None and version.is_prerelease:
        body = next((lines for declared, lines in sections if declared is None), None)

    if body is None:
        raise CIError(
            f'no section for {version} in {CHANGELOG}. A release pull request renames "## Unreleased" '
            f'to "## {version} (YYYY-MM-DD)".'
        )

    text = "\n".join(body).strip()
    if not text:
        raise CIError(f"the {version} section of {CHANGELOG} is empty; there is nothing to release")
    return text


def command_release_notes(args: argparse.Namespace) -> None:
    """Print the CHANGELOG.md section to publish as a release's notes.

    Invoked by: release.yml, job `tag-release`, piped to `gh release create
                --notes-file`.
    Requires:   the version as an argument, without a leading v.
    Outputs:    the notes on stdout.

    Fails when the section is missing, so that a release pull request which
    forgot to rename "## Unreleased" stops the release instead of publishing
    empty notes against an irreversible PyPI upload.
    """
    try:
        version = Version(args.version)
    except InvalidVersion as error:
        raise CIError(f"{args.version!r} is not a valid PEP 440 version") from error
    print(release_notes(version))


# --------------------------------------------------------------------------- #
# check-deprecations
# --------------------------------------------------------------------------- #


def pending_deprecations(root: Path) -> list[str]:
    """Every line in ``root``'s Python sources and docs that still references the placeholder."""
    found = []
    for directory, suffixes in PENDING_DEPRECATION_SCOPE.items():
        for path in sorted((root / directory).rglob("*")):
            relative = path.relative_to(root)
            if path.suffix not in suffixes or relative == PENDING_DEPRECATION_DEFINITION:
                continue
            found += [
                f"{relative}:{number}: {line.strip()}"
                for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
                if PENDING_DEPRECATION in line
            ]
    return found


def command_check_deprecations(_: argparse.Namespace) -> None:
    """Fail if a deprecation is still versioned with PENDING_DEPRECATION_RELEASE.

    Invoked by: publish.yml, job `tag`, before anything is tagged; final releases only.
    Requires:   nothing.
    Outputs:    the offending lines, if any.

    A final release's pull request replaces each reference to the placeholder with
    the version it releases (CONTRIBUTING.md, "Release Process"). This checks the
    .py and .pyi files under pyquil/ and the .rst, .md and .ipynb files under docs/. One left behind
    would report whichever version happens to be installed, so it would drift to a
    later version in the next release. Release candidates keep the placeholder, so
    the workflow skips this check for them.
    """
    found = pending_deprecations(Path("."))
    if found:
        print("\n".join(found))
        raise CIError(
            f"{len(found)} reference(s) to {PENDING_DEPRECATION} remain; replace them with the version being "
            'released (see CONTRIBUTING.md, "Release Process")'
        )
    print(f"ok: {PENDING_DEPRECATION} is referenced only by its definition in {PENDING_DEPRECATION_DEFINITION}")


# --------------------------------------------------------------------------- #
# dev-version
# --------------------------------------------------------------------------- #


#: A base version supplied for a development build, e.g. 5.0.0.
BASE_VERSION = re.compile(r"\d+\.\d+\.\d+")


def dev_version(serial: str, base: str | None = None) -> Version:
    """The version for a development build, numbered by ``serial``.

    By default the build is aimed at what comes after master's committed version,
    which is the last thing released: the release being stabilised if master is
    mid-rc, and otherwise the next minor. ``base`` overrides that, e.g. 5.0.0 for
    a branch carrying a breaking change, but it must still come after master's
    last release.
    """
    current = committed_version()
    if current.is_devrelease:
        raise CIError(f"{current} is a development version and must never be committed")
    if base:
        if not BASE_VERSION.fullmatch(base):
            raise CIError(f"base version {base!r} must be a plain MAJOR.MINOR.PATCH, e.g. 5.0.0")
        # While master is on an rc, its final version is still to come and is a
        # valid target; otherwise master's version is released and is not.
        if Version(base) < Version(current.base_version) or (
            not current.is_prerelease and Version(base) == current
        ):
            raise CIError(f"base version {base} does not come after master's version, {current}")
    elif current.is_prerelease:
        base = current.base_version
    else:
        base = f"{current.major}.{current.minor + 1}.0"
    version = f"{base}.dev{serial}"
    if not DEV_VERSION.fullmatch(version):
        raise CIError(f"derived version {version!r} is not a well-formed development version")
    return Version(version)


def dev_serial(now: datetime) -> str:
    """The serial for a development build made at ``now``: its UTC time, YYYYMMDDHHMMSS.

    Always increasing, readable as a date, and independent of GitHub's run
    counter. Two builds in the same second would share a version; the second
    upload is then refused by PyPI, which never accepts a version twice.
    """
    return now.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")


def command_dev_version(args: argparse.Namespace) -> None:
    """Derive the version for a development build.

    Invoked by: publish-dev.yml, job `build`, in a checkout of master.
    Requires:   nothing.
    Outputs:    version.

    The serial is the current UTC time (see dev_serial). The base is derived
    from master's version unless --base is given.
    """
    version = dev_version(dev_serial(datetime.now(timezone.utc)), args.base or None)
    print(f"master is at {committed_version()}; building {version}")
    emit(version=str(version))


# --------------------------------------------------------------------------- #
# verify-dev-dist
# --------------------------------------------------------------------------- #


def _dist_metadata(path: Path) -> str:
    """The core metadata (PKG-INFO / METADATA) inside a built sdist or wheel."""
    import tarfile  # noqa: PLC0415
    import zipfile  # noqa: PLC0415

    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
            if len(names) != 1:
                raise CIError(f"{path.name} does not contain exactly one .dist-info/METADATA")
            return archive.read(names[0]).decode("utf-8")
    with tarfile.open(path) as archive:
        names = [n for n in archive.getnames() if re.fullmatch(r"[^/]+/PKG-INFO", n)]
        if len(names) != 1:
            raise CIError(f"{path.name} does not contain exactly one top-level PKG-INFO")
        member = archive.extractfile(names[0])
        if member is None:
            raise CIError(f"{path.name}: PKG-INFO is not a regular file")
        return member.read().decode("utf-8")


def verify_dev_dist(dist: Path, version: str) -> list[Path]:
    """Check that ``dist`` holds only pyquil distributions of dev ``version``.

    The files were built from an unreviewed branch, in a job without publishing
    credentials. This is what stops that job from handing the publish job
    anything but a development build of pyquil.
    """
    if not DEV_VERSION.fullmatch(version):
        raise CIError(f"refusing to publish {version!r} as a development build")
    files = sorted(p for p in dist.iterdir()) if dist.is_dir() else []
    if not files:
        raise CIError(f"no distributions found in {dist}")
    expected_sdist = f"pyquil-{version}.tar.gz"
    wheel = re.compile(rf"pyquil-{re.escape(version)}-[^-]+-[^-]+-[^-]+\.whl")
    if expected_sdist not in [p.name for p in files] or not any(wheel.fullmatch(p.name) for p in files):
        raise CIError(f"expected {expected_sdist} and a pyquil {version} wheel in {dist}")
    for path in files:
        if not path.is_file() or not (path.name == expected_sdist or wheel.fullmatch(path.name)):
            raise CIError(f"unexpected file in {dist}: {path.name}")
        fields = dict(
            line.split(": ", 1) for line in _dist_metadata(path).splitlines() if line.startswith(("Name: ", "Version: "))
        )
        if fields.get("Name", "").lower() != "pyquil" or fields.get("Version") != version:
            raise CIError(f"{path.name} declares {fields.get('Name')} {fields.get('Version')}, not pyquil {version}")
    return files


def command_verify_dev_dist(args: argparse.Namespace) -> None:
    """Check the built files are a pyquil dev build of the given version, and nothing else.

    Invoked by: publish-dev.yml, job `publish`, in a checkout of master, before
                the upload.
    Requires:   nothing beyond the standard library.
    Outputs:    none; exits non-zero if anything else is in the directory.
    """
    for path in verify_dev_dist(Path(args.dist), args.version):
        print(f"ok: {path.name}")


# --------------------------------------------------------------------------- #
# patch-grpc-web
# --------------------------------------------------------------------------- #


def patch_grpc_web(root: Path) -> None:
    """Rewrite pyproject.toml and _version.py in place for the grpc-web variant."""
    import toml  # noqa: PLC0415  (only this command needs a TOML writer)

    with open(root / "pyproject.toml", "r+", encoding="utf-8") as handle:
        data = toml.load(handle)

        # Renames the published package, but not the import name.
        data["project"] = {"name": "pyquil-grpc-web"}
        data["tool"]["poetry"]["name"] = "pyquil-grpc-web"

        # Same dependency definition, under the grpc-web name.
        dependencies = data["tool"]["poetry"]["dependencies"]
        dependencies["qcs-sdk-python-grpc-web"] = dependencies.pop("qcs-sdk-python")

        handle.seek(0)
        handle.write(toml.dumps(data))
        handle.truncate()

    # `__package__` resolves to pyquil, but this package is pyquil_grpc_web.
    version_file = root / "pyquil" / "_version.py"
    version_file.write_text(
        version_file.read_text(encoding="utf-8").replace("__package__", '"pyquil_grpc_web"'),
        encoding="utf-8",
    )


def command_patch_grpc_web(_: argparse.Namespace) -> None:
    """Rewrite pyproject.toml in place to build the pyquil-grpc-web variant.

    Invoked by: publish.yml, job `build-publish-grpc-web`, before the build.
    Requires:   the `toml` package, which publish.yml pip-installs for this step.
                It is deliberately not a project dependency: that runner installs
                no project dependencies, so the workflow must provide it either
                way. Imported inside this command so the others do not need it.
    Outputs:    none; edits pyproject.toml and pyquil/_version.py in the
                runner's tree only.

    Renames the published package and swaps the qcs-sdk-python dependency for
    its grpc-web build, keeping the import name as pyquil.
    """
    patch_grpc_web(Path(__file__).resolve().parent.parent)
    print("patched pyproject.toml and pyquil/_version.py for pyquil-grpc-web")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ci.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, handler in (
        ("detect-release", command_detect_release),
        ("dev-version", command_dev_version),
        ("verify-dev-dist", command_verify_dev_dist),
        ("release-notes", command_release_notes),
        ("check-deprecations", command_check_deprecations),
        ("patch-grpc-web", command_patch_grpc_web),
    ):
        doc = textwrap.dedent(handler.__doc__ or "").strip()
        subparser = commands.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        subparser.set_defaults(handler=handler)
        if name == "detect-release":
            subparser.add_argument(
                "--version",
                help="re-publish this already-released version instead of detecting one",
            )
        if name == "release-notes":
            subparser.add_argument("version", help="version to print notes for, without a leading v")
        if name == "dev-version":
            subparser.add_argument(
                "--base",
                help="MAJOR.MINOR.PATCH to build towards instead of deriving it from master; empty means derive",
            )
        if name == "verify-dev-dist":
            subparser.add_argument("dist", help="directory holding the built distributions")
            subparser.add_argument("version", help="the derived development version")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.handler(args)
    except CIError as error:
        print(f"::error::{error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
