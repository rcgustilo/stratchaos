import numpy as np
import pytest

import stratchaos as sc


def test_logistic_lyapunov_r4_is_ln2():
    assert abs(sc.lyapunov(sc.LogisticMap(4.0)).value - np.log(2)) < 0.01


def test_logistic_regular_negative():
    assert sc.lyapunov(sc.LogisticMap(3.2)).value < 0


def test_cournot_flip_threshold_at_2():
    g = sc.cournot()
    for alpha, stable in [(1.9, True), (2.1, False)]:
        d = sc.GradientPlay(g, alpha, proportional=True)
        x, ok = sc.find_fixed_point(d, [0.3, 0.35])
        assert ok and np.allclose(x, 1 / 3, atol=1e-8)
        st = sc.stability(d, x)
        assert st.stable is stable
        assert np.isclose(sorted(st.eigenvalues.real)[0], 1 - alpha, atol=1e-5)


def test_cournot_chaos_and_period_two():
    g = sc.cournot()
    assert sc.classify(sc.GradientPlay(g, 2.2, proportional=True)) == "period-2"
    assert sc.classify(sc.GradientPlay(g, 2.7, proportional=True)) == "chaotic"


def test_replicator_rps_converges_for_negative_tie():
    assert sc.classify(sc.Replicator(sc.rps(-0.3))) == "fixed point"


def test_mwu_zero_sum_drifts_away():
    d = sc.MultiplicativeWeights(sc.matching_pennies(), 0.3)
    traj = sc.simulate(d, steps=3000)
    assert np.linalg.norm(traj[-1] - 0.5) > np.linalg.norm(traj[0] - 0.5)


def test_gda_bilinear_diverges_extragradient_converges():
    b = sc.bilinear()
    gda = sc.simulate(sc.GradientPlay(b, 0.1), steps=400)
    assert np.linalg.norm(gda[-1]) > 10
    eg = sc.Extragradient(sc.GradientPlay(b, 0.1), a=5.0)
    s = eg.initial()
    for _ in range(400):
        s = eg.step(s)
    assert np.linalg.norm(eg.observe(s)) < 1e-2


def test_relaxation_closed_form():
    # optimal inertia for Cournot at alpha(a-c)=2.7 is kappa* = 1 - 1.5/2.7
    kappa, rho = sc.optimal_relaxation([-2.7, -0.9])
    assert abs(kappa - (1 - 1.5 / 2.7)) < 0.02 and abs(rho - 0.5) < 0.02


def test_spectral_design_handles_pure_rotation():
    d = sc.spectral_design([0.5j, -0.5j])
    assert d.rho < 0.9


@pytest.mark.parametrize("dyn,target", [
    (sc.GradientPlay(sc.cournot(), 2.7, proportional=True), np.full(2, 1 / 3)),
    (sc.GradientPlay(sc.bilinear(), 0.1), np.zeros(2)),
    (sc.MultiplicativeWeights(sc.rps(0.0), 0.1), np.full(3, 1 / 3)),
    (sc.Replicator(sc.sato_rps(0.5, -0.5), dt=0.1), np.full(6, 1 / 3)),
])
def test_anis_stabilises(dyn, target):
    c = sc.ANIS(dyn)
    s = c.initial()
    for _ in range(1500):
        s = c.step(s)
    assert np.linalg.norm(c.observe(s) - target) < 1e-6


def test_anis_is_non_invasive():
    d = sc.GradientPlay(sc.cournot(), 1.5, proportional=True)
    c = sc.ANIS(d)
    s = c.wrap(np.full(2, 1 / 3))
    for _ in range(50):
        s = c.step(s)
    assert np.allclose(c.observe(s), 1 / 3, atol=1e-12)


def test_zero_one_test():
    chaotic = sc.simulate(sc.LogisticMap(3.97), steps=3000, burn=500)[:, 0]
    regular = sc.simulate(sc.LogisticMap(3.2), steps=3000, burn=500)[:, 0]
    assert sc.zero_one_test(chaotic) > 0.8
    assert sc.zero_one_test(regular) < 0.2


def test_bifurcation_runs():
    res = sc.bifurcation(lambda r: sc.LogisticMap(r), np.linspace(2.8, 4, 20), burn=200, keep=50, lyap_steps=300)
    assert len(res.points) == 20 and np.isfinite(res.lyapunov).all()
