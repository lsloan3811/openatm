# Publishing

How to release openatm: the climatology data once (and whenever it changes), then each package version.

---

## 1. One-time setup

1. **Make the repository public.** The package downloads climatologies from this repository's GitHub releases, and release files of a private repository cannot be downloaded anonymously.
2. **PyPI trusted publisher.** On [pypi.org](https://pypi.org), under *Your projects → Publishing → Add a new pending publisher*, enter:
   * PyPI project name: `openatm`
   * Owner: `lsloan3811`, repository: `openatm`
   * Workflow: `release.yml`, environment: `pypi`
3. On GitHub, create the environment `pypi` (*Settings → Environments*).

No API token is stored anywhere: the release workflow authenticates to PyPI with GitHub's OIDC token.

---

## 2. Data release (`data-v1`)

The six files in `data/clim/` must be attached to a release tagged `data-v1`, under the names in `src/openatm/data_manifest.json` (`asset` where an entry has one: in `data-v1`, `far.npz` is `far_merra2.npz`).

With the GitHub CLI:

```bash
git lfs pull
gh release create data-v1 data/clim/*.npz \
    --title "Climatology data v1" \
    --notes "Site climatologies downloaded by openatm on first use. See THIRD_PARTY_LICENSES.md for sources."
```

Or on github.com: *Releases → Draft a new release*, tag `data-v1`, upload the six `.npz` files, publish.

The release workflow ignores tags that do not start with `v`, so this does not publish to PyPI.

Check that a download works from a clean folder:

```bash
OPENATM_DATA=/tmp/openatm-test openatm data download far
```

### When the climatologies change

1. Rebuild them into `data/clim/`.
2. Regenerate the manifest: `openatm data manifest > src/openatm/data_manifest.json`.
3. Upload them to a new release (`data-v2`), set `DATA_RELEASE = "data-v2"` in `src/openatm/paths.py`, and release a new package version. Old package versions keep downloading `data-v1`, which must stay published.

---

## 3. Package release

1. Bump `version` in `pyproject.toml` and `__version__` in `src/openatm/__init__.py` (a test checks they match), and add a `CHANGELOG.md` entry.
2. Check locally:

   ```bash
   python -m pytest
   uv build                      # or: python -m build
   ```

   Inspect `dist/`: the wheel should hold only `openatm/*.py`, `py.typed` and `data_manifest.json` (well under 1 MB), and the sdist `src/`, `examples/`, `tests/` and the top-level documents, but not `data/`.

3. Install the wheel into a fresh environment and run an example:

   ```bash
   python -m venv /tmp/oa && /tmp/oa/bin/pip install dist/openatm-*.whl
   /tmp/oa/bin/python examples/1_mean_profile.py
   ```

4. Commit, push, then create a GitHub release with a tag `v<version>` (e.g. `v0.1.0`). Publishing the release runs `.github/workflows/release.yml`, which builds and uploads to PyPI.

### Manual upload (instead of the workflow)

```bash
python -m pip install build twine
python -m build
python -m twine upload dist/*
```

`twine` asks for a PyPI API token (username `__token__`).
