# Contributing to pyQuil

Welcome to pyQuil, and thanks for wanting to be a contributor! 🎉

This guide is to help walk you through how to open issues and pull requests for the pyQuil
project, as well as share some general how-tos for development, testing, and maintenance.

If all you want to do is ask a question, you should do so in our
[Rigetti Forest Slack Workspace][slack-invite] rather than opening an issue. Otherwise,
read on to learn more!

This project and everyone participating in it are governed by pyQuil's
[Code of Conduct](.github/CODE_OF_CONDUCT.md). In contributing, you are expected
to uphold this code. Please report unacceptable behavior by contacting support@rigetti.com.

## Table of Contents

[Ways to Contribute](#ways-to-contribute)

- [Reporting a Bug](#reporting-a-bug)

- [Requesting an Enhancement](#requesting-an-enhancement)

- [Choosing an Issue to Address](#choosing-an-issue-to-address)

- [Making a Pull Request](#making-a-pull-request)

- [Updating the Changelog](#updating-the-changelog)

- [Adding a Tutorial Notebook](#adding-a-tutorial-notebook)

[Developer How-Tos](#developer-how-tos)

- [Install Dependencies](#install-dependencies)

- [Style Guidelines](#style-guidelines)

- [Running the Tests](#running-the-tests)

- [Building the Docs](#building-the-docs)

- [Working with the Parser](#working-with-the-parser)

- [Deprecating an API](#deprecating-an-api)

- [Using the Docker Image](#using-the-docker-image)

[Tips for Maintainers](#tips-for-maintainers)

- [Merging a Pull Request](#merging-a-pull-request)

- [Managing the CI Pipelines](#managing-the-ci-pipelines)

- [Release Process](#release-process)

- [Issue and PR Labels](#issue-and-pr-labels)

## Ways to Contribute

### Reporting a Bug

If you've encountered an error or unexpected behavior when using pyQuil, please file a
[bug report](https://github.com/rigetti/pyquil/issues/new?assignees=&labels=bug+%3Abug%3A&template=BUG_REPORT.md&title=).
Make sure to fill out the sections that allow us to reproduce the issue and understand
the context of your development environment. We welcome the opportunity to improve pyQuil,
so don't be shy if you think you've found a problem!

### Requesting an Enhancement

If you have an idea for a new addition to pyQuil, please let us know by creating a
[feature request](https://github.com/rigetti/pyquil/issues/new?assignees=&labels=enhancement+%3Asparkles%3A&template=FEATURE_REQUEST.md&title=).
The more information you can provide, the easier it will be for the pyQuil developers
to implement! A clear description of the problem being addressed, a potential solution,
and any alternatives you've considered are all great things to include.

### Choosing an Issue to Address

Rather than opening an issue, if you'd like to work on one that currently exists, we
have some issue labels that make it easy to figure out where to start. The
[good first issue][good-first-issue-label] label references issues that we think a
newcomer wouldn't have too much trouble taking on. In addition, the
[help wanted][help-wanted-label] label is for issues that the team would like to
see completed, but that we don't currently have the bandwidth for.

### Making a Pull Request

Once you've selected an issue to tackle, [forked the repository](https://github.com/rigetti/pyquil/fork), and made your changes, the next step is to [open a pull request](https://github.com/rigetti/pyquil/compare)! We've made opening one easy by providing a [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) that includes a checklist of things to complete before asking for code review. Additionally, all CI checks must pass before the PR will be merged. We look forward to reviewing your work! 🙂

### Updating the Changelog

Our changelog conventions are based on [keep a changelog](https://keepachangelog.com/en/1.1.0/).

We define a user impacting change to include changes to any of the following:

* the public API, including exception types
* memory and computational performance
* the security model
* deprecations
* Python version requirements
* default values
* dependencies with any of the above implications

These changes require a bullet in [`CHANGELOG.md`](CHANGELOG.md), under the "Unreleased"
heading at the top. Put it under `### Features`, `### Fixes`, `### Breaking Changes` or
`### Documentation`; add that subheading if not yet present and link your pull
request at the end:

```markdown
## Unreleased

### Features

- A gate angle may be any Quil arithmetic expression over declared memory, so the
  parametric programs `quilc` emits simulate without rewriting.
  ([#1869](https://github.com/rigetti/pyquil/pull/1869))
```

Write a sentence or two in the present tense, for someone reading the release notes rather
than the diff. A pull request that includes no user-impacting change (see
[Updating the Changelog]), such as a test or a CI tweak,
doesn't require an entry. 

### Adding a Tutorial Notebook

You may have noticed that the `examples` directory has been removed from pyQuil, and a
"launch binder" badge was added to the README. We decided to move all the example notebooks
into a separate repository, [rigetti/forest-tutorials][forest-tutorials], so that they could
be run on [Binder][mybinder], which provides a web-based setup-free execution environment
for [Jupyter][jupyter] notebooks. We're always looking for new tutorials to help people
learn about quantum programming, so if you'd like to contribute one, make a pull request
to that repository directly!

## Developer How-Tos

### Install Dependencies

Before running any of the below commands, you'll need to install [Poetry][poetry] and run the
following from the top-level directory of this repo:

```bash
poetry install
```

[poetry]: https://python-poetry.org

### Style Guidelines

We use [ruff](https://docs.astral.sh/ruff/) to enforce lint and formatting requirements as part of CI. You can run these
tests yourself locally by running `make check-style` (to check for violations of the linting rules)
and `make check-format` (to see if `ruff` would reformat the code) in the top-level directory of
the repository. If you aren't presented with any errors, then that means your code satisfies all
the linting and formatting requirements. If `make check-format` fails, it will present you with a
diff, which you can resolve by running `make format`. The ruff formatter is opinionated, but
saves a lot of time by removing the need for style nitpicks in PR review. The configuration for
`ruff` can be found in `pyproject.toml`.

In addition to linting and formatting, we use type hints for all parameters and return values,
following the [PEP 484 syntax][pep-484]. This is enforced as part of the CI via the command
`make check-types`, which uses the popular static typechecker [mypy](http://mypy-lang.org/).
For more information on the specific configuration of `mypy` that we use for typechecking, please
refer to the [`mypy.ini`](mypy.ini) file. Also, because we use the `typing` module, types (e.g.
`type` and `rtype` entries) should be omitted when writing (useful) [Sphinx-style][sphinx]
docstrings for classes, methods, and functions.

All of these style-related tests can be performed locally with a single command, by running the
following:

```bash
make check-all
```

### Running the Tests

We use `pytest` to run the pyQuil unit tests. These are run automatically on Python 3.7 and
3.8 as part of the CI pipeline, but you can run them yourself locally as well. Many of the
tests depend on having running QVM and quilc servers. To start them, run each of the following
in a separate terminal window:

```bash
docker run --rm -it -p 5555:5555 rigetti/quilc -R -P
```

```bash
docker run --rm -it -p 5000:5000 rigetti/qvm -S
```

> **Note:** The above commands require [Docker][docker], but you can also download the QVM and
> quilc as part of the [Forest SDK][forest], and run them directly with `qvm -S` and
> `quilc -R -P`, respectively.

Once the QVM and quilc servers are running, you can run all the unit/integration tests with:

```bash
make test
```

To skip [slow tests](#slow-tests), you may run:

```bash
make test-fast
```

You can run documentation tests with:

```bash
make doctest
```

You can run end-to-end tests with:

```bash
make e2e TEST_QUANTUM_PROCESSOR=<quantum processor ID>
```

Or you may run all tests (unit/integration/e2e) with:

```bash
make test-all TEST_QUANTUM_PROCESSOR=<quantum processor ID>
```

> **Note:** for `TEST_QUANTUM_PROCESSOR`, supply a value similar to what you would supply to
> `get_qc()`. End-to-end tests are most useful against a real QPU, but they can also be run
> against a QVM (e.g. `make e2e TEST_QUANTUM_PROCESSOR=2q-qvm`).

#### Documentation Tests

We utilize doctests to validate the examples in both our docstrings and Sphinx documentation. This
ensures that they are correct and remain up to date.

When contributing, consider adding an example to illustrate to users how pyQuil should be used.

To add an example to a docstring, we use Python's [doctest module](https://docs.python.org/3/library/doctest.html#module-doctest).
As a quick primer, you can add a doctest to a docstring by pre-pending your example code with `>>> `
and following it with the expected output. For example:

```py
def hello_world():
    """Prints Hello World!
    >>> hello_world()
    Hello World!
    """
    print("Hello World!")
```

To customize how output is validated, take a look at [the available option flags](https://docs.python.org/3/library/doctest.html#option-flags).

If you want to add an example to Sphinx, here's a quick guide. Your example will be split between a hidden `testsetup` block 
and a visible `testcode` block. Your expected output will go in a `testoutput` block. Each block shares a test name to tell 
Sphinx that they are related. Building off the previous hello world example:

```rst
.. testsetup:: hello_world
   # Code in the `testsetup` block doesn't appear in the documentation.
   # Put any code that your example might need, but would unnecessarily
   # clutter the documentation here.
   from foo import hello_world

.. testcode:: hello_world
   # Code in the `testcode` block will appear in the documentation.
   # Include code needed to illustrate your example here
   hello_world()

.. testoutput:: hello_world
   Hello World!
```

In many cases, this simple structure will suffice, but consider reading the [Sphinx doctest documentation](https://www.sphinx-doc.org/en/master/usage/extensions/doctest.html)
for more details on how to use it for more complex examples.

#### Slow Tests

Some tests (particularly those related to operator estimation and readout symmetrization)
require a nontrivial amount of computation. For this reason, they have been marked
as slow and are not run unless `pytest` is given the `--runslow` option, which is defined
in the [`conftest.py`](test/unit/conftest.py) file.

For a full, up-to-date list of these slow tests, you may invoke (from the top-level directory):

```bash
grep -A 1 -r pytest.mark.slow  test/unit/
```

#### Seeded Tests

When making considerable changes to `operator_estimation.py`, we recommend that you set the
`pytest` option `--use-seed` (as defined in [`conftest.py`](test/unit/conftest.py)) to `False`
to make sure you have not broken anything. Thus, the command is:

```bash
pytest --use-seed=False <path/to/test-file-or-dir>
```

#### Code Coverage

In addition to testing the source code for correctness, we use `pytest` and the `pytest-cov`
plugin to calculate code coverage (via the `make test` command).

The coverage report omits the autogenerated parser code, the `external` module, and all of
the test code (as is specified in the [`.coveragerc`](.coveragerc) configuration file).

#### Summary

All of the above `pytest` variations can be mixed and matched according to what you're
trying to accomplish. For example, if you want to carefully test the operator estimation
code, run all of the slow tests, and also calculate code coverage, you could run:

```bash
pytest --cov=pyquil --use-seed=False --runslow <path/to/test-file-or-dir>
```

#### Benchmarks

We use benchmarks to ensure the performance of pyQuil is tracked over time, preventing unintended 
regressions. Benchmarks are written and run using [pytest-benchmark](https://pytest-benchmark.readthedocs.io/en/latest/).
This plugin provides a fixture called `benchmark` that can be used to benchmark a Python function.

For organization, all benchmarks are located in the `test/benchmarks` directory. To run the 
benchmarks, use the command:

```
pytest -v test/benchmarks  # or use the Makefile: `make bench`
```

Note that benchmark results are unique to your machine. They can't be directly compared to benchmark
results on another machine unless it's a machine with identical specifications running in a similar
environment. To track performance over time in a controlled way, we use _continuous benchmarking_.
When a PR is opened, CI will run the benchmarks and compare the results to the most recent results
on the `master` branch. Since CI always uses the same image and workflow, the results should be
reasonably consistent. That said, the runners could share resources or do something else unexpected
that impacts the benchmarks. If you get unexpected results, you may want to re-run the benchmark
to see if the results are consistent. When opening or reviewing a PR, you should evaluate the results
and ensure there are no unexpected regressions.

Continuous benchmarking is implemented with 
[bencher](https://bencher.dev/docs/tutorial/quick-start/). See their documentation for more
information.

### Building the Docs

We use [Sphinx](http://www.sphinx-doc.org/en/master/) to build the documentation, and host it on
[Read the Docs](https://readthedocs.org/) (RTD), which rebuilds the [pyQuil docs](https://pyquil.readthedocs.io)
on each push to `master` and each release tag. RTD and the required "Build and test documentation"
CI job both build with `make docs` (see [`readthedocs.yml`](readthedocs.yml)), so keep any change
to how the docs build in that target rather than in either pipeline. You can also build the docs
locally to make sure that everything renders correctly.

Before you can build the docs locally, you must make sure to install `pandoc` via your favorite
OS-level package manager (e.g. `brew`, `apt`, `yum`) in order to convert the [Changelog](CHANGELOG.md)
into reStructuredText (RST). Once you have done this, run the following from the top-level directory
of this repo:

```bash
make docs
```

If the build is successful, then you can navigate to the newly-created `docs/build`
directory and open the `index.html` file in your browser (`open index.html` works on macOS,
for example). You can then click around the docs just as if they were hosted on RTD, and
verify that everything looks right!

### Working with the Parser

The parser is implemented with Lark. See the [parser README](pyquil/_parser/README.md).

### Deprecating an API

Deprecate a class, function or method with the `deprecated.sphinx.deprecated` decorator, writing
the reason inline and point to a replacement, if any. [`pyquil/_deprecation.py`](pyquil/_deprecation.py):

```python
from deprecated.sphinx import deprecated

from pyquil._deprecation import PENDING_DEPRECATION_RELEASE, QUAX_REPLACEMENT_NOTE, PyQuilDeprecationWarning


@deprecated(
    version=PENDING_DEPRECATION_RELEASE,
    line_length=0,  # stops the reason from being wrapped, which would break its URL
    reason=f"To be removed in pyQuil v5, where TrajectorySimulator ... instead. {QUAX_REPLACEMENT_NOTE}",
    category=PyQuilDeprecationWarning,
)
class QVM: ...
```

For anything the decorator can't express, such as a whole module or only some uses of a function,
call `warnings.warn` with `PyQuilDeprecationWarning` and a `stacklevel` that points at the caller,
ending the message with `-- Deprecated since version {PENDING_DEPRECATION_RELEASE}.`.

Give the version as `PENDING_DEPRECATION_RELEASE`. Until the release, it evaluates to the installed
pyQuil version; the release pull request replaces it (see [Release Process](#release-process)).
Also add a bullet to `CHANGELOG.md` (see [Updating the Changelog]).

### Using the Docker Image

Rather than having a user go through the effort of setting up their local Forest
environment (a Python virtual environment with pyQuil installed, along with quilc
and qvm servers running), the Forest [Docker](https://www.docker.com/) image gives a
convenient way to quickly get started with quantum programming. This is not a wholesale
replacement for locally installing the Forest SDK, as Docker containers are ephemeral
filesystems, and therefore are not the best solution when the data they produce need
to be persisted.

The [`rigetti/forest`][docker-forest] Docker image is built
and pushed to DockerHub automatically as part of the CI pipeline. Developers can also
build the image locally by running `make docker` from the top-level directory. This
creates an image tagged by a shortened version of the current git commit hash (run
`docker images` to see all local images). To then start a container from this image, run:

```bash
docker run -it rigetti/forest:<commit hash>
```

Where `<commit hash>` is replaced by the actual git commit hash. This will drop you into an
`ipython` REPL with pyQuil installed and `quilc` / `qvm` servers running in the background.
Exiting the REPL (via `C-d`) will additionally shut down the Docker container and return
you to the shell that ran the image. Docker images typically only have one running process,
but we leverage an [`entrypoint.sh`](entrypoint.sh) script to initialize the Forest SDK
runtime when the container starts up.

The image is defined by its [Dockerfile](Dockerfile), along with a [`.dockerignore`](.dockerignore)
to indicate which files to omit when building the image. It is additionally important to
note that this image depends on a collection of parent images, pinned to specific versions.
This pinning ensures reproducibility, but requires that these versions be updated manually
as necessary. The section of the Dockerfile that would need to be edited looks something like
this:

```dockerfile
ARG quilc_version=1.20.0
ARG qvm_version=1.17.1
ARG python_version=3.7
```

Once a version has been changed, committed, and pushed, the CI will then use that new
version in all builds going forward.

## Tips for Maintainers

### Merging a Pull Request

When merging PRs, we have a few guidelines:

1. Double-check that the PR author has completed everything in the PR checklist that is applicable to the changes.
2. If the PR includes user-impacting changes (see [Updating the Changelog]), check that it adds a bullet under "Unreleased" in [`CHANGELOG.md`](CHANGELOG.md). This message will land in the release notes.
3. Always use the "squash and merge" option so that every PR corresponds to one commit. This keeps the git history clean and encourages many small (quickly reviewable) PRs rather than behemoth ones with lots of commits.
4. When pressing the merge button, each commit message will be turned into a bullet point below the title of the issue. Make sure to truncate the PR title to ~50 characters so it fits on one line in the commit history, and delete any spurious bullet points that add no meaningful content. Also make sure the final commit message is formatted correctly for [Conventional Commits].

### Managing the CI Pipelines

The CI/CD pipelines that underpin pyQuil are critical for supporting the job of its maintainer.
They validate formatting, style, correctness, and good code practice, and also build and
distribute the repository via [PyPI][pypi] and [DockerHub][docker-forest], all with minimal human
intervention. These pipelines almost always work as expected, but every now and then something goes
wrong, and it requires a deeper dive.

We use [GitHub Actions][gha] (GHA), configured in the [`.github/workflows`](.github/workflows)
directory: checks and tests for PRs, benchmarks, and publishing to PyPI and DockerHub on release.

### Release Process

A release is the result of merging a release pull request: the version is read from `pyproject.toml`,
and nothing writes to `master` on its own; the version bump and release notes are explicitly included
in the PR diff.

1. **Open a release PR.** Pick the next version according to [semantic versioning][semver]
   and set it in `pyproject.toml` (e.g. `poetry version 4.19.0`). In `CHANGELOG.md`, rename
   the "Unreleased" heading to, for example, `## 4.19.0 (2026-09-14)`; leave a fresh, empty
   `## Unreleased` above it.

   Then replace every reference to `PENDING_DEPRECATION_RELEASE` (see
   [Deprecating an API](#deprecating-an-api)) with the hardcoded release version, so
   `{PENDING_DEPRECATION_RELEASE}` becomes `4.19.0`, and `.. deprecated:: PENDING_DEPRECATION_RELEASE`
   becomes `.. deprecated:: 4.19.0`.
   `git grep -n PENDING_DEPRECATION_RELEASE -- pyquil docs ':!pyquil/_deprecation.py'` lists any
   dangling references. The release workflow runs the same check before tagging and stops if it
   finds any.

2. **Merge it**, once CI is green.

3. **Approve the PyPI upload**, if the `pypi` environment is configured to require it.
   Every publish goes through that one environment, so whatever it requires applies to
   release candidates too.

Notes and considerations:

* The workflow detects version changes in `pyproject.toml`, creates a tag, and drafts the
  [GitHub release][gh-releases] with the relevant `CHANGELOG.md` content.
* The workflow then uploads to [PyPI][pypi] and [DockerHub][docker-forest] (image tags
  `latest` and `<version>`). The docs on [Read the Docs][rtd] update separately based on
  a Github webhook.
* PyPI uploads use [Trusted Publishing][trusted-publishing] with a short-lived token via
  OIDC.
* The workflow only ever runs on `master`.

#### Release candidates

A release candidate may be published in the exact same manner as an official release as
described above with three exceptions:

* The `pyproject.toml` version must have a proper [pep-440] release candidate suffix.
* **Leave the changelog entries under "Unreleased"**; the pull request that ships the
  final release renames the heading. The GitHub release is marked as a prerelease.
* **Leave `PENDING_DEPRECATION_RELEASE` in place.** Only the pull request that ships the final
  release replaces it with the version.

#### Development builds

A development build publishes a pull request's head commit to PyPI, so it can be installed
and tried before merge. It is meant for code that has already been reviewed: the person
approving the upload is approving that commit. Anyone with write access to the repository
can start one.

1. **Build it.** Every push to a pull request queues a **Build dev** run, which waits for
   approval. In the pull request's checks, open **Build dev**, then **Review deployments →
   dev-build → Approve and deploy**. It builds the commit that run was queued for, even if
   the branch has moved since; a newer push cancels the older waiting run.

   Optionally, before approving, add a label `dev-base:MAJOR.MINOR.PATCH` to the pull request
   for the release it is heading towards, e.g. `dev-base:5.0.0` for a breaking change or
   `dev-base:4.24.1` for a fix. It must come after `master`'s latest release. Without one,
   the base is derived (see below).

2. **Approve the PyPI upload.** When the build succeeds, **Publish dev build** starts on its
   own on `master` and waits at the `pypi` environment; the build's summary links to it. The
   waiting job is named after the version and the commit, e.g. "Publish pyquil
   4.25.0.dev20261215143005 from 1a2b3c4…": check that the commit is the one that was reviewed,
   then **Review deployments → pypi → Approve and deploy**.

3. **Install it.** The publish run's summary shows the `pip install` line, e.g.
   `pip install pyquil==4.25.0.dev20261215143005`. Share that with whoever is testing the
   change.

Pull requests from forks don't get a **Build dev** run: push the commit to a branch in this
repository and open a pull request from that. A branch that predates `build-dev.yml` needs to
merge or rebase onto `master` first.

Notes and considerations:

* The version is `<base>.dev<UTC timestamp>`, e.g. `4.25.0.dev20261215143005` for a build at
  14:30:05 UTC on 2026-12-15. Unless **base-version** is set, the base is the next minor after
  `master`'s version (or, while `master` is on a release candidate, the release being
  stabilised). The branch's own `pyproject.toml` version is ignored, so don't bump it. A
  version can't carry the commit SHA (PEP 440 allows only digits after `.dev`, and PyPI
  refuses `+local` labels), so the job names and run summaries record it instead.
* Only `pyquil` is published: no `pyquil-grpc-web`, no Docker image, no tag, no GitHub release,
  and nothing is committed to any branch.
* **Development builds are prereleases.** `pip install pyquil` never installs one, but
  `pip install --pre pyquil` installs the newest prerelease of any kind, and that is often
  a development build: `4.25.0.dev…` outranks `4.24.0`, and a build with base `5.0.0` outranks
  every 4.x release. Anyone installing with `--pre` should expect untested code from an
  unmerged branch. To get a release candidate specifically, ask for it by version, e.g.
  `pip install pyquil==4.25.0rc1`.
* A published build can't be replaced. To pick up new commits, build again; the new build
  gets a new timestamp.
* The two workflows are split so that the branch's code never runs where credentials do.
  **Build dev** runs on the pull request, with no publishing credentials, and anything it
  caches stays scoped to that pull request. **Publish dev build** runs only `master`'s code: it downloads
  the build's files, refuses anything but a `pyquil` `.devN` of a version `master` hasn't
  released, and uploads. Its credentials come from the `pypi` environment, which admits
  only `master`.
* **Provenance.** The build run attests the files it built, signed with the identity of
  `build-dev.yml` at that pull request and commit. Check a file with
  `gh attestation verify <file> --repo rigetti/pyquil`. The upload itself carries no PyPI
  attestation, because one made by the publish run would name `master` as the source.

#### When something goes wrong

A release is done once its **GitHub release** exists. Until then every push to `master`
retries it, skipping whatever already succeeded -- an existing tag, an existing release, a
version already on PyPI.

* **A check failed before the release was created**, for example because the changelog is
  missing a section for the version. Nothing has been published. Fix it on `master` and
  the next push completes the release.
* **The release exists but PyPI does not have it**, because the approval was rejected or
  expired, or because one of the two packages failed. Re-run the workflow: Actions →
  **Release pyQuil** → **Run workflow**, from `master`, with the version.
* **The version was wrong.** Delete the tag and the GitHub release, and open a corrected
  release PR with a new version.

### Issue and PR Labels

We use a collection of labels to add metadata to the issues and pull requests in the pyQuil project.

| Label                                           | Description                        |
|-------------------------------------------------|------------------------------------|
| [`bug 🐛`][bug-label]                           | An issue that needs fixing.        |
| [`devops 🚀`][devops-label]                     | An issue related to CI/CD.         |
| [`discussion 🤔`][discussion-label]             | For design discussions.            |
| [`documentation 📝`][documentation-label]       | An issue for improving docs.       |
| [`enhancement ✨`][enhancement-label]            | A request for a new feature.       |
| [`good first issue 👶`][good-first-issue-label] | A place to get started.            |
| [`help wanted 👋`][help-wanted-label]           | Looking for takers.                |
| [`quality 🎨`][quality-label]                   | Improve code quality.              |
| [`refactor 🔨`][refactor-label]                 | Rework existing functionality.     |
| [`work in progress 🚧`][wip-label]              | This PR is not ready to be merged. |

[bug-label]: https://github.com/rigetti/pyquil/labels/bug%20%3Abug%3A
[Conventional Commits]: (https://www.conventionalcommits.org/en/v1.0.0/)
[devops-label]: https://github.com/rigetti/pyquil/labels/devops%20%3Arocket%3A
[discussion-label]: https://github.com/rigetti/pyquil/labels/discussion%20%3Athinking%3A
[documentation-label]: https://github.com/rigetti/pyquil/labels/documentation%20%3Amemo%3A
[enhancement-label]: https://github.com/rigetti/pyquil/labels/enhancement%20%3Asparkles%3A
[good-first-issue-label]: https://github.com/rigetti/pyquil/labels/good%20first%20issue%20%3Ababy%3A
[help-wanted-label]: https://github.com/rigetti/pyquil/labels/help%20wanted%20%3Awave%3A
[quality-label]: https://github.com/rigetti/pyquil/labels/quality%20%3Aart%3A
[refactor-label]: https://github.com/rigetti/pyquil/labels/refactor%20%3Ahammer%3A
[wip-label]: https://github.com/rigetti/pyquil/labels/work%20in%20progress%20%3Aconstruction%3A
[slack-invite]: https://join.slack.com/t/rigetti-forest/shared_invite/enQtNTUyNTE1ODg3MzE2LWQwNzBlMjZlMmNlN2M5MzQyZDlmOGViODQ5ODI0NWMwNmYzODY4YTc2ZjdjOTNmNzhiYTk2YjVhNTE2NTRkODY
[docker]: https://www.docker.com/products/docker-desktop
[docker-forest]: https://hub.docker.com/r/rigetti/forest
[forest]: https://qcs.rigetti.com/sdk-downloads
[forest-tutorials]: https://github.com/rigetti/forest-tutorials
[gha]: https://github.com/rigetti/pyquil/actions
[gh-releases]: https://github.com/rigetti/pyquil/releases
[jupyter]: https://jupyter.org/
[mybinder]: https://mybinder.org
[pep-440]: https://peps.python.org/pep-0440/#pre-releases
[pep-484]: https://www.python.org/dev/peps/pep-0484/
[pypi]: https://pypi.org/project/pyquil/
[rtd]: https://readthedocs.org/projects/pyquil/
[semver]: https://semver.org/
[sphinx]: https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html
[trusted-publishing]: https://docs.pypi.org/trusted-publishers/
