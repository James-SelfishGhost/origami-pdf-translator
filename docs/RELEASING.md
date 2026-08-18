# Release procedure

This repository publishes source-based GitHub releases. The installer resolves
the latest GitHub tag and downloads that tag's source archive; release assets
are not required.

Last verified with `v0.1.5`.

## Prerequisites

- Work on `main` with the intended release changes reviewed.
- `uv`, Git, and the GitHub CLI (`gh`) must be installed.
- `gh auth status` must show access to `James-SelfishGhost/origami-pdf-translator`.
- Fetch published tags before choosing the next semantic version:

```sh
git fetch --tags origin
git tag --sort=-version:refname
gh release list --limit 10
```

## 1. Bump the version

Update the same version in all three files:

- `pyproject.toml`
- `src/origami_pdf/__init__.py`
- `uv.lock`

Then refresh the lockfile and confirm the installed metadata:

```sh
uv lock
uv run python -c "import importlib.metadata, origami_pdf; print(importlib.metadata.version('origami-pdf'), origami_pdf.__version__)"
```

`origami-pdf --version` is not currently implemented; do not use it as the version check.

## 2. Run the release gates

These match the repository CI workflow and add a distribution build:

```sh
uv run ruff check .
uv run pyright
uv run pytest -q
uv build
git diff --check
```

Do not release if any command fails. Before staging, run
`git status --short --untracked-files=all` and account for every path. Source
PDFs, run directories, generated page images, OCR/translation artifacts,
API-response caches, and translated books are private/generated data and must
remain untracked. Any untracked file that is not an intentional release change
must remain unstaged.

## 3. Commit and tag

Stage only the reviewed paths; never use `git add -A` in the release procedure.
Inspect the complete staged patch before committing:

```sh
git add <reviewed-path> [<reviewed-path> ...]
git diff --cached --name-status
git diff --cached --check
git diff --cached
git commit -m "Release vX.Y.Z" -m "Concise release summary."
```

Confirm that the release commit contains only publishable files, then create
and push an annotated tag:

```sh
git ls-tree -r --name-only HEAD
git tag -a vX.Y.Z -m "Origami PDF Translator vX.Y.Z"
git push --atomic origin main vX.Y.Z
```

Confirm that both remote refs landed on the same release commit:

```sh
RELEASE_COMMIT="$(git rev-parse HEAD)"
REMOTE_MAIN="$(git ls-remote origin refs/heads/main | cut -f1)"
REMOTE_TAG="$(git ls-remote origin "refs/tags/vX.Y.Z^{}" | cut -f1)"
test "$REMOTE_MAIN" = "$RELEASE_COMMIT"
test "$REMOTE_TAG" = "$RELEASE_COMMIT"
```

The tag must point to the release commit containing the matching package
version. Because GitHub publishes the tag's source archive, the tracked-file
listing is also the release archive's content boundary.

## 4. Publish the GitHub release

Write concrete release notes covering behavior changes, migrations,
verification evidence, and remaining hardware or quality gates. Prepare and
review them in a temporary file, then publish from the already-pushed tag:

```sh
RELEASE_NOTES="$(mktemp)"
${EDITOR:-vi} "$RELEASE_NOTES"
cat "$RELEASE_NOTES"
gh release create vX.Y.Z \
  --title "Origami PDF Translator vX.Y.Z" \
  --notes-file "$RELEASE_NOTES" \
  --verify-tag
rm "$RELEASE_NOTES"
```

Do not attach `dist/` artifacts unless the installation design changes; the managed installer consumes GitHub's tagged source archive.

## 5. Verify publication

Re-run the remote-ref comparison above, then inspect the published release:

```sh
gh release view vX.Y.Z \
  --json name,tagName,targetCommitish,isDraft,isPrerelease,publishedAt,url
```

Acceptance criteria:

- The release is neither a draft nor a prerelease unless intentionally requested.
- The displayed tag is `vX.Y.Z`.
- The peeled remote tag and remote `main` both equal the release commit.
- The release page is reachable.
- `gh release list` marks the new version `Latest` rather than merely listing
  it first.
