from sma.catalog import OPT


def test_petsc_help_formats():
    for line, name, val in [
        ("  -s1_ksp_type <now cg : formerly gmres>: Krylov method (one of) cg gmres (KSPSetType)", "ksp_type", "now cg : formerly gmres"),
        ("  -s1_ksp_rtol: <now 1e-05 : formerly 1e-05>: Relative decrease (KSPSetTolerances)", "ksp_rtol", "now 1e-05 : formerly 1e-05"),
        ("  -s1_ksp_norm_type: <now PRECONDITIONED : formerly PRECONDITIONED> KSP Norm type (choose one of) NONE (KSPSetNormType)",
         "ksp_norm_type", "now PRECONDITIONED : formerly PRECONDITIONED"),
        ("  -s49_pc_hypre_boomeramg_coarsen_type: <now unknown : formerly unknown> Coarsen type (choose one of) PMIS HMIS (None)",
         "pc_hypre_boomeramg_coarsen_type", "now unknown : formerly unknown"),
    ]:
        m = OPT.match(line)
        assert m, line
        assert m.group(2) == name and m.group(3) == val
