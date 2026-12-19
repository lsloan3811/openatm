import functools
import hashlib
import http.server
import threading

import pytest

from openatm import paths
from openatm.exceptions import ClimatologyNotFoundError, DataDownloadError


@pytest.fixture
def data_env(tmp_path, monkeypatch):
    """An empty data directory, a local "release" serving one file, and a manifest for it under another name."""
    clim = tmp_path / "data" / "clim"
    served = tmp_path / "release"
    served.mkdir()
    payload = b"not really a climatology" * 1000
    (served / "test_merra2.npz").write_bytes(payload)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(paths, "CLIM_DIR", clim)
    monkeypatch.setattr(paths, "DATA_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setattr(paths, "PUBLISHED", {
        "test.npz": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "asset": "test_merra2.npz"},
        "broken.npz": {"bytes": 10, "sha256": "0" * 64},
    })
    monkeypatch.delenv("OPENATM_OFFLINE", raising=False)
    yield clim, served
    server.shutdown()


def test_download_on_first_use_then_cached(data_env):
    clim, _ = data_env
    path = paths.resolve_climatology("test")  # saved as test.npz, whatever the release calls it
    assert path == clim / "test.npz" and path.is_file()
    assert paths.list_climatologies() == ["test"]
    assert paths.resolve_climatology("test.npz") == path


def test_bad_hash_is_rejected(data_env):
    clim, served = data_env
    (served / "broken.npz").write_bytes(b"0123456789")
    with pytest.raises(DataDownloadError):
        paths.download_climatology("broken")
    assert not any(clim.glob("broken*"))


def test_offline_and_unknown_names(data_env, monkeypatch):
    with pytest.raises(ClimatologyNotFoundError):
        paths.resolve_climatology("nowhere")
    monkeypatch.setenv("OPENATM_OFFLINE", "1")
    with pytest.raises(ClimatologyNotFoundError, match="openatm data download test"):
        paths.resolve_climatology("test")


def test_lfs_pointer_is_reported(data_env):
    clim, _ = data_env
    clim.mkdir(parents=True)
    (clim / "test.npz").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(ClimatologyNotFoundError, match="Git LFS pointer"):
        paths.resolve_climatology("test")


def test_published_manifest_is_well_formed():
    published = paths.published_climatologies()
    assert {"blackrock", "far", "spaceport", "blackrock_igra", "far_igra", "spaceport_igra"} <= set(published)
    for entry in paths.PUBLISHED.values():
        assert entry["bytes"] > 0 and len(entry["sha256"]) == 64
