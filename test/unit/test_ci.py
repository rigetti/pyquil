"""Tests for scripts/ci.py, the helpers the release workflows depend on."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]

# scripts/ is not a package, so load ci.py by path. It must be registered in
# sys.modules before it is executed, because @dataclass looks its own module up
# there while building the class.
_spec = importlib.util.spec_from_file_location("pyquil_ci", ROOT / "scripts" / "ci.py")
ci = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ci
_spec.loader.exec_module(ci)


def write_version(version: str) -> None:
    Path("pyproject.toml").write_text(f'[tool.poetry]\nname = "pyquil"\nversion = "{version}"\n')


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A checkout at 4.18.0, with the process chdir'd into it."""
    monkeypatch.chdir(tmp_path)
    write_version("4.18.0")
    return tmp_path


class TestDetectRelease:
    def test_an_unreleased_version_is_released(self, repo):
        write_version("4.19.0")
        release, _ = ci.detect_release(already_released=lambda _: False)
        assert release.is_release
        assert str(release.version) == "4.19.0"
        assert not release.is_prerelease

    def test_a_release_candidate_is_flagged_as_a_prerelease(self, repo):
        write_version("4.19.0rc1")
        release, _ = ci.detect_release(already_released=lambda _: False)
        assert release.is_release
        assert release.is_prerelease

    def test_an_already_released_version_is_not_released_again(self, repo):
        """This is what makes an ordinary push to master a no-op."""
        release, reason = ci.detect_release(already_released=lambda _: True)
        assert not release.is_release
        assert release.version is None
        assert "already been released" in reason

    def test_a_tag_without_a_release_still_releases(self, repo):
        """A tag with no release behind it is a release that died part way.

        The tag alone must not wedge it: the workflow's tag and release steps are
        each skipped if already done, so a later push finishes the job.
        """
        release, _ = ci.detect_release(already_released=lambda _: False)
        assert release.is_release

    def test_the_version_is_normalised(self, repo):
        """The tag and the release-exists probe use the canonical spelling."""
        write_version("4.19.0-rc.1")
        release, _ = ci.detect_release(already_released=lambda _: False)
        assert str(release.version) == "4.19.0rc1"

    def test_a_committed_dev_version_is_refused(self, repo):
        write_version("4.19.0.dev1")
        with pytest.raises(ci.CIError, match="must never be committed"):
            ci.detect_release(already_released=lambda _: False)

    def test_an_unparseable_version_is_refused(self, repo):
        write_version("not-a-version")
        with pytest.raises(ci.CIError, match="not a valid PEP 440 version"):
            ci.detect_release(already_released=lambda _: False)

    def test_a_version_override_is_taken_at_face_value(self, repo):
        """Re-publishing an existing release must not be gated on it being unreleased."""
        args = ci.build_parser().parse_args(["detect-release", "--version", "4.19.0"])
        assert args.version == "4.19.0"

    def test_release_exists_reports_false_without_a_release(self, repo, monkeypatch):
        """The default probe shells out to gh; a non-zero exit means not released."""
        monkeypatch.setattr(
            ci.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(args=a, returncode=1),
        )
        assert not ci.release_exists(Version("4.19.0"))


class TestReleaseNotes:
    CHANGELOG = """# Changelog

## Unreleased

### Features

- Something not yet released.

## 4.18.0 (2026-08-19)

### Features

- The released thing.

### Fixes

- The fixed thing.

## 4.17.0 (2025-10-08)

- Older.
"""

    @pytest.fixture(autouse=True)
    def changelog(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        Path("CHANGELOG.md").write_text(self.CHANGELOG)

    def test_returns_only_the_requested_section(self):
        notes = ci.release_notes(Version("4.18.0"))
        assert "The released thing." in notes
        assert "The fixed thing." in notes
        assert "Older." not in notes
        assert "Something not yet released." not in notes

    def test_a_prerelease_falls_back_to_unreleased(self):
        assert "Something not yet released." in ci.release_notes(Version("4.19.0rc1"))

    def test_a_respelled_heading_still_matches(self):
        Path("CHANGELOG.md").write_text("## 4.18.0-rc.1 (2026-08-19)\n\n- Entry.\n")
        assert "Entry." in ci.release_notes(Version("4.18.0rc1"))

    def test_a_missing_section_is_an_error(self):
        with pytest.raises(ci.CIError, match="no section for 9.9.9"):
            ci.release_notes(Version("9.9.9"))

    def test_a_stranded_prerelease_section_is_an_error(self):
        """An rc that renamed its heading would silently truncate the final notes."""
        Path("CHANGELOG.md").write_text(
            "## 4.19.0 (2026-09-24)\n\n- Landed after the rc.\n\n"
            "## 4.19.0rc1 (2026-09-17)\n\n- Feature A.\n\n"
            "## 4.18.0 (2026-08-19)\n\n- Old.\n"
        )
        with pytest.raises(ci.CIError, match="4.19.0rc1"):
            ci.release_notes(Version("4.19.0"))

    def test_a_prerelease_section_of_another_version_is_fine(self):
        Path("CHANGELOG.md").write_text(
            "## 4.19.0 (2026-09-24)\n\n- Entry.\n\n## 4.18.0rc1 (2026-08-01)\n\n- Belongs to the previous cycle.\n"
        )
        assert "Entry." in ci.release_notes(Version("4.19.0"))

    def test_the_prerelease_itself_is_unaffected_by_the_check(self):
        """The check guards final releases only; an rc may have its own section."""
        Path("CHANGELOG.md").write_text("## 4.19.0rc1 (2026-09-17)\n\n- Feature A.\n")
        assert "Feature A." in ci.release_notes(Version("4.19.0rc1"))

    def test_an_empty_section_is_an_error(self):
        Path("CHANGELOG.md").write_text("## 4.19.0 (2026-09-14)\n\n## 4.18.0 (2026-08-19)\n\n- Entry.\n")
        with pytest.raises(ci.CIError, match="is empty"):
            ci.release_notes(Version("4.19.0"))


class TestCheckDeprecations:
    @pytest.fixture
    def root(self, tmp_path, monkeypatch):
        """A checkout whose only reference to the placeholder is its definition."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pyquil").mkdir()
        (tmp_path / "pyquil" / "_deprecation.py").write_text('PENDING_DEPRECATION_RELEASE = "4.18.0"\n')
        (tmp_path / "pyquil" / "quil.py").write_text('@deprecated(version="4.19.0", reason="Gone.")\n')
        return tmp_path

    def test_a_fully_versioned_release_passes(self, root, capsys):
        assert ci.pending_deprecations(root) == []
        ci.command_check_deprecations(None)
        assert "ok:" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("path", "line"),
        [
            ("pyquil/api/_qvm.py", "    version=PENDING_DEPRECATION_RELEASE,"),
            ("pyquil/pyqvm.py", '    f"... -- Deprecated since version {PENDING_DEPRECATION_RELEASE}.",'),
            ("pyquil/pyqvm.py", ".. deprecated:: PENDING_DEPRECATION_RELEASE"),
            ("pyquil/api/_qvm.pyi", "from pyquil._deprecation import PENDING_DEPRECATION_RELEASE"),
            ("docs/source/noise.rst", ".. deprecated:: PENDING_DEPRECATION_RELEASE"),
            ("docs/source/guide.md", "Deprecated since PENDING_DEPRECATION_RELEASE."),
            ("docs/source/tutorial.ipynb", '"source": ["Deprecated since PENDING_DEPRECATION_RELEASE."]'),
        ],
    )
    def test_a_dangling_reference_fails(self, root, path, line):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(f"first line\n{line}\n")
        assert ci.pending_deprecations(root) == [f"{path}:2: {line.strip()}"]
        with pytest.raises(ci.CIError, match="1 reference"):
            ci.command_check_deprecations(None)

    @pytest.mark.parametrize(
        "path",
        ["CONTRIBUTING.md", "test/unit/test_deprecation.py", "pyquil/README.md", "docs/source/conf.py"],
    )
    def test_only_python_sources_and_doc_pages_are_checked(self, root, path):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("PENDING_DEPRECATION_RELEASE\n")
        assert ci.pending_deprecations(root) == []

    def test_is_a_subcommand(self):
        args = ci.build_parser().parse_args(["check-deprecations"])
        assert args.handler is ci.command_check_deprecations


class TestPatchGrpcWeb:
    PYPROJECT = """[tool.poetry]
name = "pyquil"
version = "4.18.0"
description = "A Python library."

[tool.poetry.dependencies]
python = ">=3.11, <3.13"
numpy = ">=1.26,<3"
qcs-sdk-python = ">=0.20.1,<0.22"
quil = ">=0.15.3,<0.18"

[tool.poetry.extras]
latex = ["ipython"]

[build-system]
requires = ["poetry-core>=1.0.0"]
build-backend = "poetry.core.masonry.api"
"""

    VERSION_PY = "from importlib.metadata import version\n\npyquil_version = version(__package__)\n"

    @pytest.fixture
    def root(self, tmp_path):
        (tmp_path / "pyquil").mkdir()
        (tmp_path / "pyproject.toml").write_text(self.PYPROJECT)
        (tmp_path / "pyquil" / "_version.py").write_text(self.VERSION_PY)
        return tmp_path

    def parsed(self, root):
        import tomllib

        return tomllib.loads((root / "pyproject.toml").read_text())

    def test_renames_the_published_package(self, root):
        ci.patch_grpc_web(root)
        data = self.parsed(root)
        assert data["tool"]["poetry"]["name"] == "pyquil-grpc-web"
        assert data["project"]["name"] == "pyquil-grpc-web"

    def test_swaps_the_dependency_keeping_its_constraint(self, root):
        ci.patch_grpc_web(root)
        dependencies = self.parsed(root)["tool"]["poetry"]["dependencies"]
        assert "qcs-sdk-python" not in dependencies
        assert dependencies["qcs-sdk-python-grpc-web"] == ">=0.20.1,<0.22"

    def test_leaves_everything_else_alone(self, root):
        ci.patch_grpc_web(root)
        data = self.parsed(root)
        dependencies = data["tool"]["poetry"]["dependencies"]
        assert data["tool"]["poetry"]["version"] == "4.18.0"
        assert dependencies["numpy"] == ">=1.26,<3"
        assert dependencies["quil"] == ">=0.15.3,<0.18"
        assert data["tool"]["poetry"]["extras"] == {"latex": ["ipython"]}
        assert data["build-system"]["build-backend"] == "poetry.core.masonry.api"

    def test_rewrites_the_package_name_lookup(self, root):
        ci.patch_grpc_web(root)
        source = (root / "pyquil" / "_version.py").read_text()
        assert 'version("pyquil_grpc_web")' in source
        assert "__package__" not in source

    def test_the_result_is_still_valid_toml(self, root):
        ci.patch_grpc_web(root)
        self.parsed(root)  # raises if not


class TestDevVersion:
    def test_targets_the_next_minor_after_a_final_release(self, repo):
        assert str(ci.dev_version("42")) == "4.19.0.dev42"

    def test_targets_the_release_being_stabilised_during_an_rc(self, repo):
        write_version("4.19.0rc2")
        assert str(ci.dev_version("7")) == "4.19.0.dev7"

    def test_a_committed_dev_version_is_refused(self, repo):
        write_version("4.19.0.dev1")
        with pytest.raises(ci.CIError, match="must never be committed"):
            ci.dev_version("1")

    def test_a_non_numeric_serial_is_refused(self, repo):
        with pytest.raises(ci.CIError, match="not a well-formed"):
            ci.dev_version("1a")

    def test_the_serial_is_the_utc_time(self):
        from datetime import datetime, timedelta, timezone

        pacific = timezone(timedelta(hours=-8))
        assert ci.dev_serial(datetime(2026, 12, 15, 6, 30, 5, tzinfo=pacific)) == "20261215143005"

    def test_a_timestamp_serial_is_a_valid_dev_version(self, repo):
        assert str(ci.dev_version("20261215143005")) == "4.19.0.dev20261215143005"

    def test_a_base_version_overrides_the_derived_one(self, repo):
        assert str(ci.dev_version("5", base="5.0.0")) == "5.0.0.dev5"

    def test_an_empty_base_version_derives_one(self, repo):
        assert str(ci.dev_version("5", base="")) == "4.19.0.dev5"

    def test_a_base_version_may_be_a_patch(self, repo):
        assert str(ci.dev_version("5", base="4.18.1")) == "4.18.1.dev5"

    @pytest.mark.parametrize("base", ["4.18.0", "4.17.9", "3.0.0"])
    def test_a_base_version_already_released_is_refused(self, repo, base):
        with pytest.raises(ci.CIError, match="does not come after"):
            ci.dev_version("5", base=base)

    def test_a_base_version_may_be_the_final_of_an_rc_in_progress(self, repo):
        write_version("4.19.0rc2")
        assert str(ci.dev_version("5", base="4.19.0")) == "4.19.0.dev5"

    def test_a_base_version_before_an_rc_in_progress_is_refused(self, repo):
        write_version("4.19.0rc2")
        with pytest.raises(ci.CIError, match="does not come after"):
            ci.dev_version("5", base="4.18.5")

    @pytest.mark.parametrize("base", ["5.0", "5.0.0rc1", "5.0.0.dev1", "v5.0.0", "5.0.0 ", "5.0.0+x"])
    def test_a_base_version_that_is_not_major_minor_patch_is_refused(self, repo, base):
        with pytest.raises(ci.CIError, match="plain MAJOR.MINOR.PATCH"):
            ci.dev_version("5", base=base)


def make_dist(dist: Path, version: str, *, name: str = "pyquil", file_version: str | None = None) -> None:
    """A minimal sdist and wheel whose filenames say ``file_version`` and metadata says ``name`` ``version``."""
    import io
    import tarfile
    import zipfile

    file_version = file_version or version
    dist.mkdir(exist_ok=True)
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode()
    with zipfile.ZipFile(dist / f"pyquil-{file_version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"pyquil-{file_version}.dist-info/METADATA", metadata)
    with tarfile.open(dist / f"pyquil-{file_version}.tar.gz", "w:gz") as sdist:
        info = tarfile.TarInfo(f"pyquil-{file_version}/PKG-INFO")
        info.size = len(metadata)
        sdist.addfile(info, io.BytesIO(metadata))


class TestVerifyDevDist:
    def test_a_dev_build_of_pyquil_passes(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3")
        assert len(ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")) == 2

    @pytest.mark.parametrize("version", ["4.25.0", "4.25.0rc1", "5.0.0.dev1+local", "4.25.dev1"])
    def test_anything_but_a_dev_version_is_refused(self, tmp_path, version):
        make_dist(tmp_path / "dist", version)
        with pytest.raises(ci.CIError, match="as a development build"):
            ci.verify_dev_dist(tmp_path / "dist", version)

    def test_metadata_that_disagrees_with_the_filename_is_refused(self, tmp_path):
        """A branch controls the build, so it could name a final release's files as a dev build."""
        make_dist(tmp_path / "dist", "4.25.0", file_version="4.25.0.dev3")
        with pytest.raises(ci.CIError, match="not pyquil 4.25.0.dev3"):
            ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")

    def test_another_package_is_refused(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3", name="pyquil-grpc-web")
        with pytest.raises(ci.CIError, match="not pyquil"):
            ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")

    def test_an_extra_file_is_refused(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3")
        (tmp_path / "dist" / "pyquil-4.25.0-py3-none-any.whl").write_bytes(b"")
        with pytest.raises(ci.CIError, match="unexpected file"):
            ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")

    def test_a_missing_wheel_is_refused(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3")
        (tmp_path / "dist" / "pyquil-4.25.0.dev3-py3-none-any.whl").unlink()
        with pytest.raises(ci.CIError, match="expected"):
            ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")

    def test_an_empty_directory_is_refused(self, tmp_path):
        (tmp_path / "dist").mkdir()
        with pytest.raises(ci.CIError, match="no distributions"):
            ci.verify_dev_dist(tmp_path / "dist", "4.25.0.dev3")


class TestCheckDevVersion:
    """publish-dev.yml re-checks the version the build run chose, with master's rules."""

    from datetime import UTC, datetime

    NOW = datetime(2026, 12, 15, 14, 30, 5, tzinfo=UTC)

    def check(self, version: str, master: str = "4.24.0") -> None:
        ci.check_dev_version(version, Version(master), self.NOW)

    def test_a_derived_version_passes(self):
        self.check("4.25.0.dev20261215143000")

    def test_a_chosen_base_passes(self):
        self.check("5.0.0.dev20261215143000")

    def test_the_final_of_an_rc_in_progress_passes(self):
        self.check("4.25.0.dev20261215143000", master="4.25.0rc1")

    @pytest.mark.parametrize("version", ["4.24.0.dev20261215143000", "4.23.1.dev20261215143000"])
    def test_a_released_base_is_refused(self, version):
        with pytest.raises(ci.CIError, match="does not come after"):
            self.check(version)

    @pytest.mark.parametrize("version", ["4.25.0", "4.25.0rc1", "4.25.0.dev1+local"])
    def test_anything_but_a_dev_version_is_refused(self, version):
        with pytest.raises(ci.CIError, match="as a development build"):
            self.check(version)

    @pytest.mark.parametrize("serial", ["12", "20261332143000", "202612151430000"])
    def test_a_serial_that_is_not_a_timestamp_is_refused(self, serial):
        with pytest.raises(ci.CIError, match="not a YYYYMMDDHHMMSS timestamp"):
            self.check(f"4.25.0.dev{serial}")

    def test_a_little_clock_skew_is_tolerated(self):
        self.check("4.25.0.dev20261215143500")

    def test_a_serial_in_the_future_is_refused(self):
        with pytest.raises(ci.CIError, match="in the future"):
            self.check("4.25.0.dev20261216000000")


class TestVerifyDevDistReadsTheVersion:
    def test_the_version_defaults_to_the_sdists(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3")
        assert ci.dist_version(tmp_path / "dist") == "4.25.0.dev3"
        assert len(ci.verify_dev_dist(tmp_path / "dist")) == 2

    def test_a_final_version_read_from_the_files_is_still_refused(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0")
        with pytest.raises(ci.CIError, match="as a development build"):
            ci.verify_dev_dist(tmp_path / "dist")

    def test_two_sdists_are_refused(self, tmp_path):
        make_dist(tmp_path / "dist", "4.25.0.dev3")
        make_dist(tmp_path / "dist", "4.25.0.dev4")
        with pytest.raises(ci.CIError, match="exactly one pyquil sdist"):
            ci.verify_dev_dist(tmp_path / "dist")


def test_verify_dev_dist_runs_without_packaging(tmp_path):
    """The publish job installs nothing, so this command must need only the standard library."""
    make_dist(tmp_path / "dist", "4.25.0.dev20261215143000")
    blocker = tmp_path / "block" / "packaging"
    blocker.mkdir(parents=True)
    (blocker / "__init__.py").write_text("raise ImportError('packaging is not installed here')\n")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ci.py"), "verify-dev-dist", str(tmp_path / "dist")],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(tmp_path / "block"), "PATH": os.environ.get("PATH", "")},
    )
    assert result.returncode == 0, result.stderr
    assert "version=4.25.0.dev20261215143000" in result.stdout
