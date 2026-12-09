import numpy as np
import pytest

import openatm
from openatm.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert openatm.__version__ in capsys.readouterr().out


def test_profile_command(tmp_path):
    out = tmp_path / "mean.csv"
    sig = tmp_path / "sig.csv"
    main(["profile", "--site", "far", "--top-km", "120", "--out", str(out), "--sigmas", str(sig)])
    d = np.genfromtxt(out, delimiter=",", names=True)
    assert d["alt"][0] == openatm.FAR.elevation_m and d["alt"][-1] == pytest.approx(120e3, abs=100)
    assert sig.is_file()


def test_data_path(capsys):
    main(["data", "path"])
    assert capsys.readouterr().out.strip() == str(openatm.DATA_DIR)
