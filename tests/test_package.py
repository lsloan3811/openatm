import tomllib
from pathlib import Path

import pytest

import openatm


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with open(pyproject, "rb") as f:
        assert openatm.__version__ == tomllib.load(f)["project"]["version"]


def test_public_names_import():
    for name in openatm.__all__:
        assert hasattr(openatm, name), name


def test_sites():
    assert openatm.get_site("Spaceport America") is openatm.SPACEPORT_AMERICA
    assert openatm.get_site("far") is openatm.FAR
    assert openatm.list_sites() == ["blackrock", "far", "spaceport"]
    for name in openatm.list_sites():
        openatm.get_site(name)


def test_errors_are_package_and_builtin_types():
    with pytest.raises(openatm.SiteLookupError):
        openatm.get_site("nowhere")
    with pytest.raises(KeyError):  # still a KeyError for old code
        openatm.get_site("nowhere")
    with pytest.raises(openatm.OpenAtmConfigurationError):
        openatm.SpaceWeather.preset("extreme")
    with pytest.raises(ValueError):
        openatm.AtmosphereModel(openatm.FAR, sampling="random")
    assert issubclass(openatm.ClimatologyNotFoundError, FileNotFoundError)
    assert issubclass(openatm.DataDownloadError, openatm.OpenAtmError)
