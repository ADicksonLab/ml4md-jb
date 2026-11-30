"""
Tests for argon_md.py. Run with   python test_argon_md.py   (or pytest).

Each test compares the module against an independent reference:
finite differences, an analytic result, or the 2022 course code.
"""
import numpy as np
import argon_md as md


def _perturbed_fcc(n_cells=3, rho=0.8, amp=0.05, seed=0):
    pos, L = md.fcc_lattice(n_cells, rho)
    rng = np.random.default_rng(seed)
    return pos + amp * rng.standard_normal(pos.shape), L


# --- 2022 reference code (Week-07/W7_Lecture_MD-Concepts2.ipynb), copied verbatim ---
def shortest_disp_vector_2022(posA, posB, box_size):
    r = posA - posB
    for i in range(len(posA)):
        if r[i] < -0.5 * box_size[i]:
            n = int((r[i] + 0.5 * box_size[i]) / box_size[i]) + 1
            r[i] += n * box_size[i]
        elif r[i] > 0.5 * box_size[i]:
            n = int((r[i] - 0.5 * box_size[i]) / box_size[i]) + 1
            r[i] -= n * box_size[i]
    return r


def apply_pbc_2022(positions, box_size):
    half_box_size = box_size * 0.5
    pbc_wrap_positions = np.zeros_like(positions)
    old_positions = positions
    while np.any(pbc_wrap_positions != old_positions):
        pbc_wrap_positions = np.where(positions > half_box_size, positions - box_size, positions)
        pbc_wrap_positions = np.where(positions <= -half_box_size, positions + box_size, pbc_wrap_positions)
        old_positions = pbc_wrap_positions
    return pbc_wrap_positions


def test_minimum_image_matches_2022():
    """Agrees with the 2022 function for displacements within 1.5 box lengths."""
    rng = np.random.default_rng(1)
    L = 3.7
    for _ in range(2000):
        dr = rng.uniform(-1.5 * L, 1.5 * L, 3)
        ref = shortest_disp_vector_2022(dr.copy(), np.zeros(3), [L, L, L])
        assert np.allclose(md.minimum_image(dr, L), ref)


def test_shortest_disp_vector_2022_fails_far_negative():
    """Documents a 2022 bug: int() truncates toward zero, so large negative displacements are not fixed."""
    L = 3.7
    dr = np.array([-9.94, 0.0, 0.0])
    ref = shortest_disp_vector_2022(dr.copy(), np.zeros(3), [L, L, L])
    assert abs(ref[0]) > L / 2                      # 2022 result: -13.64
    assert abs(md.minimum_image(dr, L)[0]) <= L / 2  # correct: 1.16


def test_apply_pbc_2022_fails_beyond_one_box():
    """Documents a 2022 bug: the while loop exits after one shift."""
    x = np.array([2.6 * 5.0])                      # 2.6 box lengths away, box = 5
    wrapped = apply_pbc_2022(x, np.array([5.0]))
    assert abs(wrapped[0]) > 2.5                   # still outside [-L/2, L/2]
    assert 0 <= md.wrap(x, 5.0)[0] < 5.0


def test_minimum_image_1d_example():
    assert np.isclose(md.minimum_image(np.array([0.9 - 0.1]), 1.0)[0], -0.2)


def test_pair_energy_two_atoms():
    L = 10.0
    for r in (0.95, 2.0 ** (1 / 6), 1.5, 2.4):
        pos = np.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]])
        U, F, _ = md.lj_energy_forces(pos, L, rc=2.5, shift=True)
        assert np.isclose(U, md.lj_pair_energy(r, rc=2.5, shift=True))
        assert np.allclose(F[0], -F[1])
    # minimum of the LJ potential: u = -1 at r = 2^(1/6), zero force
    pos = np.array([[0.0, 0, 0], [2.0 ** (1 / 6), 0, 0]])
    U, F, _ = md.lj_energy_forces(pos, L, rc=None)
    assert np.isclose(U, -1.0) and np.allclose(F, 0.0, atol=1e-12)


def test_pair_across_boundary():
    L = 5.0
    a = np.array([[0.2, 2.5, 2.5], [4.8, 2.5, 2.5]])     # 0.4 apart through the wall
    b = np.array([[2.3, 2.5, 2.5], [2.7, 2.5, 2.5]])     # 0.4 apart in the middle
    assert np.isclose(md.lj_energy_forces(a, L)[0], md.lj_energy_forces(b, L)[0])


def test_forces_finite_difference():
    pos, L = _perturbed_fcc()
    U0, F, _ = md.lj_energy_forces(pos, L)
    h = 1e-6
    for (a, k) in [(0, 0), (3, 1), (17, 2), (31, 0), (107, 1)]:
        p, m = pos.copy(), pos.copy()
        p[a, k] += h
        m[a, k] -= h
        num = -(md.lj_energy_forces(p, L)[0] - md.lj_energy_forces(m, L)[0]) / (2 * h)
        assert np.isclose(F[a, k], num, rtol=1e-6, atol=1e-6), (a, k, F[a, k], num)
    assert np.allclose(F.sum(axis=0), 0.0, atol=1e-10)    # Newton's third law


def test_virial_matches_volume_derivative():
    """Scaling every coordinate and the box by lambda: dU/dlambda at 1 equals -W (no cutoff)."""
    pos, L = _perturbed_fcc(rho=0.9)
    _, _, W = md.lj_energy_forces(pos, L, rc=None)
    h = 1e-6
    up = md.lj_energy_forces(pos * (1 + h), L * (1 + h), rc=None)[0]
    dn = md.lj_energy_forces(pos * (1 - h), L * (1 - h), rc=None)[0]
    assert np.isclose(-(up - dn) / (2 * h), W, rtol=1e-6)


def test_nve_energy_conservation_shifted_vs_unshifted():
    """Shifted cutoff: small, bounded fluctuations. Unshifted: jumps whenever pairs cross rc."""
    pos, L = md.fcc_lattice(3, 0.8)
    vel = md.init_velocities(len(pos), 1.0, rng=2)
    res = {}
    for shift in (True, False):
        out = md.run(pos.copy(), vel.copy(), L, 2000, dt=0.004, gamma=0.0,
                     shift=shift, save_every=1)
        res[shift] = out["E"].std()
    assert res[True] / len(pos) < 2e-4             # per-atom energy fluctuation (epsilon)
    assert res[False] > 10 * res[True]


def test_langevin_temperature():
    pos, L = md.fcc_lattice(3, 0.8)
    vel = md.init_velocities(len(pos), 1.5, rng=3)
    out = md.run(pos, vel, L, 3000, dt=0.005, T=1.5, gamma=1.0, save_every=5, seed=4)
    Tmean = out["T"][100:].mean()
    assert abs(Tmean - 1.5) < 0.05, Tmean


def test_langevin_conserves_zero_momentum():
    """Mean-free kicks: total momentum stays zero, so the box's centre of mass does not drift."""
    pos, L = md.fcc_lattice(3, 0.8)
    vel = md.init_velocities(len(pos), 1.0, rng=8)
    out = md.run(pos, vel, L, 2000, dt=0.005, T=1.0, gamma=1.0, save_every=100, seed=9)
    assert np.allclose(out["vel"].sum(axis=0), 0.0, atol=1e-9)
    com = out["pos"].mean(axis=1)
    assert np.max(np.abs(com - com[0])) < 1e-9


def test_msd_removes_com_drift():
    """A rigid translation of the whole box gives zero MSD when COM motion is removed."""
    rng = np.random.default_rng(10)
    frame = rng.uniform(0, 5, size=(50, 3))
    shift = np.cumsum(rng.normal(0, 0.1, size=(100, 1, 3)), axis=0)
    traj = frame[None] + shift
    assert np.allclose(md.msd(traj, max_lag=20), 0.0, atol=1e-20)
    assert md.msd(traj, max_lag=20, remove_com=False)[20] > 0.01


def test_rdf_ideal_gas():
    rng = np.random.default_rng(5)
    L = 10.0
    traj = rng.uniform(0, L, size=(20, 400, 3))
    r, g = md.rdf(traj, L, n_bins=25)
    assert np.allclose(g[5:], 1.0, atol=0.08)


def test_msd_random_walk():
    """Gaussian random walk with step variance 2 D dt per dimension -> MSD = 6 D t."""
    rng = np.random.default_rng(6)
    D, dt = 0.05, 0.1
    steps = rng.normal(0, np.sqrt(2 * D * dt), size=(2000, 200, 3))
    traj = np.cumsum(steps, axis=0)
    m = md.msd(traj, max_lag=200)
    assert np.isclose(md.diffusion_coefficient(m, dt, 10, 200), D, rtol=0.05)
    Dm, Dse, _ = md.diffusion_with_error(traj, dt, n_blocks=5)
    assert abs(Dm - D) < 4 * Dse + 0.05 * D


def test_autocorrelation_time_ar1():
    """AR(1): x_t = phi x_{t-1} + noise has tau_int = (1/2)(1 + phi)/(1 - phi)."""
    rng = np.random.default_rng(7)
    phi, n = 0.9, 400_000
    x = np.empty(n)
    x[0] = 0
    e = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    exact = 0.5 * (1 + phi) / (1 - phi)                    # = 9.5 samples
    assert np.isclose(md.integrated_autocorrelation_time(x), exact, rtol=0.1)
    # block averaging plateau agrees with sigma / sqrt(N_eff)
    lengths, sems = md.block_sem_curve(x)
    sem_tau = x.std() / np.sqrt(len(x) / (2 * exact))
    plateau = sems[(lengths >= 256) & (lengths <= 4096)].mean()
    assert np.isclose(plateau, sem_tau, rtol=0.2)
    assert md.naive_sem(x) < 0.4 * plateau                  # naive error bar is too small
    # white noise: tau = 1/2, N_eff = N
    assert np.isclose(md.integrated_autocorrelation_time(e), 0.5, atol=0.05)


def test_unit_conversions():
    assert np.isclose(md.to_kelvin(0.7), 83.86)
    assert np.isclose(md.to_g_per_cm3(1.0), 1.6797, rtol=2e-3)
    assert np.isclose(md.to_picoseconds(1.0), 2.156, rtol=2e-3)
    assert np.isclose(md.from_kelvin(md.to_kelvin(1.3)), 1.3)


if __name__ == "__main__":
    import sys, time
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f} s)")
            except AssertionError as exc:
                failed += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failed else 0)
