"""Campaign creation (options shared by sma campaign and sma-tools campaign-init) and the dataset helpers."""
import argparse
import json

import numpy as np
import pytest
import scipy.sparse as sp

from sma import dataset as D
from sma.campaign_state import Campaign, add_campaign_args
from sma.csr_io import write_csr, write_vec


def args(*a):
    p = argparse.ArgumentParser()
    add_campaign_args(p)
    return p.parse_args(list(a))


@pytest.fixture
def system(tmp_path):
    s = tmp_path / "sys"
    s.mkdir()
    write_csr(s / "A.csr", sp.identity(4, format="csr"))
    write_vec(s / "b.vec", np.ones(4))
    (s / "analysis.json").write_text("{}")
    (s / "system.json").write_text(json.dumps({"nrows": 4}))
    return s


def test_init_defaults(tmp_path, system):
    c = Campaign.init(tmp_path / "c", args("--system", str(system)))
    assert c.params["libs"] == ["hypre", "muelu", "petsc"] and c.params["setup_repeats"] == 1


@pytest.mark.parametrize("opt", [["--krylov", "minres"], ["--amg", "notay"], ["--libs", "amgx"]])
def test_init_refuses_unknown_families(tmp_path, system, opt):
    with pytest.raises(SystemExit, match="unknown"):
        Campaign.init(tmp_path / "c", args("--system", str(system), *opt))
    assert not (tmp_path / "c").exists()


def test_init_needs_analysis(tmp_path, system):
    (system / "analysis.json").unlink()
    with pytest.raises(SystemExit, match="analysis.json"):
        Campaign.init(tmp_path / "c", args("--system", str(system)))


def test_scrub_and_leak_pattern_agree():
    text = 'error in /lustre/fswork/projects/x/y/A.csr and /tmp/abc/run.log, /work/u/z.txt'
    s = D.scrub(text)
    assert "A.csr" in s and "run.log" in s and "z.txt" in s
    import re
    assert not re.search(D.LOCAL_ROOTS, s)


def test_rhs_published_as_matrix_market(tmp_path):
    D._write_vec_mtx_gz(np.array([1.0, 2.5]), tmp_path / "b.mtx.gz")
    import gzip
    import scipy.io
    with gzip.open(tmp_path / "b.mtx.gz") as f:
        b = scipy.io.mmread(f)
    assert np.allclose(np.asarray(b).ravel(), [1.0, 2.5])
