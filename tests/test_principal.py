"""Tests for src/weight_analysis/principal.py and src/weight_analysis/principal_analysis.py, on small
made-up matrices where the right answer is known (CPU only, no internet).

    python tests/test_principal.py
"""

import importlib.util
import os
import sys
import tempfile
import traceback

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.weight_analysis import principal as P  # noqa: E402

torch.manual_seed(0)


def check_changed_mask():
    w0 = torch.tensor([1.0, 1.0, 0.01, 0.0])
    w1 = torch.tensor([1.0005, 1.01, 0.0101, 0.001])  # +0.05%, +1%, +1%, from zero
    got = P.changed_mask(w0, w1).tolist()
    assert got == [False, True, True, True], f"changed_mask {got}: a 0.05% change is below eta = 1e-3"


def check_principal_mask_density_and_location():
    u, v = torch.tensor([3.0, 1.0, 0.1, 0.1]), torch.tensor([2.0, 1.0, 0.1, 0.1, 0.1, 0.1])
    w0 = torch.outer(u, v) + 1e-3 * torch.randn(4, 6)
    U, S, Vh = P.svd(w0)
    m = P.principal_mask(U, S, Vh, k=1, alpha=0.25)
    assert int(m.sum()) == 6, f"alpha 0.25 of 24 entries is 6, got {int(m.sum())}"
    assert bool(m[0, 0]) and bool(m[0, 1]) and not bool(m[3, 5]), "principal entries should be where u_i v_j is large"
    low = P.low_magnitude_mask(w0, alpha=0.5)
    assert int(low.sum()) == 12 and not bool(low[0, 0]), "low-magnitude mask: the 12 smallest |W0|"


def check_overlap_and_null():
    w0 = torch.randn(64, 64)
    U, S, Vh = P.svd(w0)
    princ = P.principal_mask(U, S, Vh, k=4, alpha=0.5)
    assert P.overlap(princ, princ.clone()) == 1.0, "an update exactly on the principal entries overlaps fully"
    rand = torch.rand(64, 64) < 0.3
    ov = P.overlap(princ, rand)
    assert abs(ov - 0.5) < 0.05, f"a random update should overlap about alpha = 0.5, got {ov:.3f}"
    # An update that touches only the smallest weights: the magnitude null should explain it.
    small = P.low_magnitude_mask(w0, alpha=0.2)
    real, null = P.overlap(princ, small), P.magnitude_null_overlap(princ, small, w0)
    assert abs(real - null) < 0.1, f"a magnitude-only update: real {real:.3f} and null {null:.3f} should be close"
    assert real < 0.5, "small entries are mostly not principal"


def check_angles_and_nss():
    w0 = torch.randn(32, 16)
    U0, S0, Vh0 = P.svd(w0)
    assert float(P.principal_angles(U0, U0, 4).max()) < 1e-2, "same subspace: angle 0"
    w1 = w0 - S0[0] * torch.outer(U0[:, 0], Vh0[0]) + S0[0] * torch.outer(U0[:, 5], Vh0[0])  # top direction moved
    U1, S1, Vh1 = P.svd(w1)
    assert float(P.principal_angles(U0, U1, 1).max()) > 80, "top left vector replaced by an orthogonal one: ~90 degrees"
    assert abs(P.nss(S0, P.svd(2 * w0)[1]) - 1.0) < 1e-4, "doubling W doubles every singular value: NSS 1"


def check_analyze_matrix_rows():
    w0 = torch.randn(20, 30)
    w1 = w0 + 0.01 * torch.randn(20, 30)
    rows = P.analyze_matrix(w0, w1, ranks=[2, 8, 100], alpha=0.5)
    assert [r["k"] for r in rows] == [2, 8, 20], "one row per k, capped at the matrix rank"
    need = {"frac_changed", "overlap_principal", "null_overlap_principal", "overlap_low_magnitude",
            "max_angle_left", "max_angle_right", "nss", "baseline"}
    assert need <= set(rows[0]), f"missing columns: {need - set(rows[0])}"


def check_script_on_tiny_models():
    from safetensors.torch import save_file

    spec = importlib.util.spec_from_file_location("pa", os.path.join(ROOT, "src", "weight_analysis", "principal_analysis.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with tempfile.TemporaryDirectory() as tmp:
        base, ft = os.path.join(tmp, "base"), os.path.join(tmp, "ft", "final")
        os.makedirs(base), os.makedirs(ft)
        t0 = {P.tensor_name(l, m): torch.randn(12, 8).to(torch.bfloat16) for l in range(2) for m in P.MODULES}
        t1 = {n: (w.float() + 0.05 * torch.randn_like(w.float())).contiguous() for n, w in t0.items()}  # float32, like new SFT
        save_file(t0, os.path.join(base, "model.safetensors"))
        save_file(t1, os.path.join(ft, "model.safetensors"))
        out = os.path.join(tmp, "out")
        script.main(["--base", base, "--ft", f"tiny={os.path.join(tmp, 'ft')}:final",
                     "--layers", "0", "1", "--ranks", "2", "4", "--out-dir", out])
        import pandas as pd

        df = pd.read_csv(os.path.join(out, "principal_tiny.csv"))
        assert len(df) == 2 * 7 * 2, f"2 layers x 7 modules x 2 ranks = 28 rows, got {len(df)}"
        assert df["frac_changed"].between(0, 1).all()
        import json

        recorded = json.load(open(os.path.join(out, "principal_tiny.settings.json")))["models"]
        assert set(recorded) == {"base", "tiny"} and recorded["tiny"]["fingerprint"], "settings should record each model"

        # The same weights under two names must stop the run.
        try:
            script.main(["--base", base, "--ft", f"a={os.path.join(tmp, 'ft')}:final",
                         "--ft", f"b={os.path.join(tmp, 'ft')}:final", "--layers", "0", "--out-dir", out])
        except SystemExit:
            pass
        else:
            raise AssertionError("two models with identical weights should stop the run")


if __name__ == "__main__":
    checks = [("changed_mask", check_changed_mask),
              ("principal and low-magnitude masks", check_principal_mask_density_and_location),
              ("overlap and magnitude null", check_overlap_and_null),
              ("principal angles and NSS", check_angles_and_nss),
              ("analyze_matrix rows", check_analyze_matrix_rows),
              ("script on tiny models", check_script_on_tiny_models)]
    n_pass = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception:
            print(f"FAIL  {name} crashed:")
            traceback.print_exc()
    print(f"\n{n_pass}/{len(checks)} passing")
