"""GPU-runtime dependent pieces: backend-keyed GPU rules, driver version parsing, spack template choice."""
import pytest

from sma import gpu


def _petsc(mat_type, extra=None):
    return {"lib": "petsc", "solver": "cg", "solver_params": {}, "precond_params": {"pc_type": "gamg", **(extra or {})},
            "backend_params": {"mat_type": mat_type, "vec_type": "kokkos"}}


def _status(deck, key):
    return next(f["status"] for f in gpu.classify(deck) if f["key"] == key)


def test_backend_lists(monkeypatch):
    assert _status(_petsc("aijcusparse"), "mat_type") == "gpu"
    assert _status(_petsc("aijhipsparse"), "mat_type") == "host_only"
    monkeypatch.setenv("SMA_GPU_BACKEND", "hip")
    gpu.rules.cache_clear()
    assert _status(_petsc("aijhipsparse"), "mat_type") == "gpu"
    assert _status(_petsc("aijcusparse"), "mat_type") == "host_only"
    assert gpu.rules()["petsc"]["factor_gpu_solvers"] == ["kokkos", "hipsparse"]


def test_prolongator_filter_hint(monkeypatch):
    monkeypatch.setenv("SMA_GPU_BACKEND", "hip")
    gpu.rules.cache_clear()
    f = [f for f in gpu.classify(_petsc("aijkokkos", {"pc_gamg_prolongator_filter": 1})) if f["status"] == "invalid"]
    assert f and "aijhipsparse" in f[0]["note"]


def test_backend_required(monkeypatch):
    monkeypatch.delenv("SMA_GPU_BACKEND")
    gpu.rules.cache_clear()
    with pytest.raises(SystemExit):
        gpu.rules()


def test_rocm_smi_driver():
    from sma.worker.dispatcher import parse_rocm_smi
    text = "============ ROCm System Management Interface ============\nDriver version: 6.19.4\n=====\n"
    assert parse_rocm_smi(text) == "6.19.4"
    assert parse_rocm_smi("") is None


def test_spack_template_per_backend(tmp_path, monkeypatch):
    from sma import spackenv
    repo = tmp_path / "repo"
    (repo / "machines" / "m").mkdir(parents=True)
    (repo / "spack").mkdir()
    (repo / "machines" / "m" / "packages.yaml.in").write_text("prefix: @ROCM_PREFIX@\ntarget: @HOST_TARGET@\n")
    (repo / "spack" / "spack.yaml.in").write_text("- a @GPU@ +x\n- t @GPU@ +y @TRILINOS_GPU@\n- kk @KK_GPU@\n")
    monkeypatch.setattr(spackenv, "REPO_DIR", repo)
    monkeypatch.setenv("SMA_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("SMA_ROCM_PREFIX", str(tmp_path))
    monkeypatch.setenv("SMA_HOST_TARGET", "zen4")
    monkeypatch.setenv("SMA_GPU_BACKEND", "hip")
    assert spackenv.render("m", "gfx942").read_text() == "# sma: rendered for machine m, hip gfx942\n" + (
        "- a +rocm amdgpu_target=gfx942 +x\n- t +rocm amdgpu_target=gfx942 +y\n- kk +rocblas +rocsparse +rocsolver\n")
    assert (tmp_path / "work" / "env" / "packages.yaml").read_text() == f"prefix: {tmp_path}\ntarget: zen4\n"
    monkeypatch.setenv("SMA_GPU_BACKEND", "cuda")
    with pytest.raises(SystemExit, match="one SMA_WORK per machine"):  # same SMA_WORK, another GPU
        spackenv.render("m", "90")
    monkeypatch.setenv("SMA_WORK", str(tmp_path / "work-cuda"))
    assert spackenv.render("m", "90").read_text() == "# sma: rendered for machine m, cuda 90\n" + (
        "- a +cuda cuda_arch=90 +x\n- t +cuda cuda_arch=90 +y +wrapper +cusparse\n"
        "- kk +cublas +cusparse +cusolver +execspace_cuda +memspace_cudaspace\n")


def test_spack_template_unknown_placeholder(tmp_path, monkeypatch):
    from sma import spackenv
    repo = tmp_path / "repo"
    (repo / "machines" / "m").mkdir(parents=True)
    (repo / "spack").mkdir()
    (repo / "machines" / "m" / "packages.yaml.in").write_text("packages: {}\n")
    (repo / "spack" / "spack.yaml.in").write_text("- a @NOPE@\n")
    monkeypatch.setattr(spackenv, "REPO_DIR", repo)
    monkeypatch.setenv("SMA_WORK", str(tmp_path / "work"))
    with pytest.raises(SystemExit, match="NOPE"):
        spackenv.render("m", "90")
