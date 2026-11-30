"""
argon_md.py -- reference Lennard-Jones (argon) MD code for BMB 961 Week 3.

Everything inside this module is in **reduced Lennard-Jones units**:

    length       sigma    (argon: 3.405 Angstrom)
    energy       epsilon  (argon: epsilon / k_B = 119.8 K)
    mass         m        (argon: 39.948 Da)
    time         tau = sigma * sqrt(m / epsilon)   (argon: about 2.16 ps)
    temperature  T* = k_B T / epsilon               (argon: T = 119.8 K * T*)
    density      rho* = N sigma^3 / V               (argon: about 1.68 g/cm^3 * rho*)

so that sigma = epsilon = m = k_B = 1. The helper functions near the top
(`to_kelvin`, `to_g_per_cm3`, ...) use `pint` to convert reduced numbers into
laboratory units for comparison with experiment.

Conventions used throughout (same as the course notation table):
    pos   positions r_i, shape (N, 3), stored *unwrapped* (see `wrap`)
    vel   velocities v_i, shape (N, 3)
    L     box edge length (cubic box)
    U     potential energy
    F     forces F_i = -dU/dr_i, shape (N, 3)

Positions are never wrapped during a simulation. Forces only need the
minimum-image displacement, which is the same whether or not the atoms are
wrapped, and keeping the unwrapped positions means that the mean squared
displacement (MSD) can be computed directly from the trajectory.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Argon parameters and unit conversion (pint)
# ---------------------------------------------------------------------------
try:
    import pint
    ureg = pint.UnitRegistry()
except ImportError:          # the module still works without pint; conversions do not
    ureg = None

ARGON = {
    "sigma_angstrom": 3.405,       # LJ size parameter
    "epsilon_over_kB_K": 119.8,    # LJ well depth divided by Boltzmann's constant
    "mass_Da": 39.948,             # atomic mass
}


def _argon_quantities():
    """Return sigma, epsilon, m and tau of argon as pint quantities."""
    if ureg is None:
        raise ImportError("pint is required for unit conversion")
    sigma = ARGON["sigma_angstrom"] * ureg.angstrom
    epsilon = (ARGON["epsilon_over_kB_K"] * ureg.kelvin * ureg.boltzmann_constant).to(ureg.joule)
    m = (ARGON["mass_Da"] * ureg.dalton).to(ureg.kg)
    tau = (sigma * (m / epsilon) ** 0.5).to(ureg.picosecond)
    return sigma, epsilon, m, tau


def to_kelvin(T_reduced):
    """Reduced temperature T* -> temperature in K (T = T* epsilon / k_B)."""
    return np.asarray(T_reduced) * ARGON["epsilon_over_kB_K"]


def from_kelvin(T_K):
    """Temperature in K -> reduced temperature T*."""
    return np.asarray(T_K) / ARGON["epsilon_over_kB_K"]


def to_g_per_cm3(rho_reduced):
    """Reduced number density rho* = N sigma^3 / V -> mass density in g/cm^3."""
    sigma, _, m, _ = _argon_quantities()
    factor = (m / sigma ** 3).to(ureg.gram / ureg.centimeter ** 3).magnitude
    return np.asarray(rho_reduced) * factor


def from_g_per_cm3(rho_g_cm3):
    """Mass density in g/cm^3 -> reduced number density rho*."""
    return np.asarray(rho_g_cm3) / to_g_per_cm3(1.0)


def to_picoseconds(t_reduced):
    """Reduced time (units of tau) -> time in ps."""
    _, _, _, tau = _argon_quantities()
    return np.asarray(t_reduced) * tau.magnitude


def to_cm2_per_s(D_reduced):
    """Reduced diffusion coefficient (sigma^2 / tau) -> cm^2/s."""
    sigma, _, _, tau = _argon_quantities()
    factor = (sigma ** 2 / tau).to(ureg.centimeter ** 2 / ureg.second).magnitude
    return np.asarray(D_reduced) * factor


def to_angstrom(x_reduced):
    """Reduced length (units of sigma) -> Angstrom."""
    return np.asarray(x_reduced) * ARGON["sigma_angstrom"]


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------
def box_length(N, rho):
    """Edge length L of a cubic box holding N atoms at reduced density rho = N / L^3."""
    return (N / rho) ** (1.0 / 3.0)


def fcc_lattice(n_cells, rho):
    """
    Face-centred cubic crystal of N = 4 n_cells^3 atoms at reduced density rho.

    Returns (pos, L): positions with shape (N, 3) and the box edge length.
    Argon freezes into an fcc crystal, so this is the natural solid start;
    it is also a convenient non-overlapping start for a liquid or a gas.
    """
    N = 4 * n_cells ** 3
    L = box_length(N, rho)
    a = L / n_cells                                     # edge of one unit cell
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
                      [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(n_cells)
                      for j in range(n_cells) for k in range(n_cells)], dtype=float)
    pos = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a
    pos += 0.25 * a                                     # keep atoms off the box faces
    return pos, L


def init_velocities(N, T, rng=None):
    """
    Maxwell-Boltzmann velocities at reduced temperature T (mass m = 1).

    Each velocity component is drawn from a normal distribution with variance
    k_B T / m = T. The centre-of-mass velocity is removed so that the box does
    not drift.
    """
    rng = np.random.default_rng(rng)
    vel = rng.normal(0.0, np.sqrt(T), size=(N, 3))
    vel -= vel.mean(axis=0)
    return vel


# ---------------------------------------------------------------------------
# Periodic boundary conditions
# ---------------------------------------------------------------------------
def wrap(pos, L):
    """Put every coordinate back inside the box [0, L). Used for output and the RDF only."""
    return pos - L * np.floor(pos / L)


def minimum_image(dr, L):
    """
    Minimum-image displacement: shift each component of dr by a whole number of
    box lengths so that it lies in [-L/2, L/2].

    Example (1-D, L = 1): atoms at x = 0.9 and x = 0.1 have dr = 0.8 directly,
    but the nearest image is dr = 0.8 - 1 = -0.2 across the boundary.
    """
    return dr - L * np.round(dr / L)


# ---------------------------------------------------------------------------
# Lennard-Jones energy, forces and virial (O(N^2), vectorized)
# ---------------------------------------------------------------------------
def lj_pair_energy(r, rc=None, shift=True):
    """
    LJ pair energy u(r) = 4 [ (1/r)^12 - (1/r)^6 ] in reduced units.

    With a cutoff rc, u = 0 beyond rc. With shift=True, u(rc) is subtracted
    inside the cutoff so that the energy is continuous at rc (no jump when a
    pair crosses the cutoff).
    """
    r = np.asarray(r, dtype=float)
    inv6 = r ** -6
    u = 4.0 * (inv6 ** 2 - inv6)
    if rc is not None:
        if shift:
            u = u - 4.0 * (rc ** -12 - rc ** -6)
        u = np.where(r < rc, u, 0.0)
    return u


def lj_energy_forces(pos, L, rc=2.5, shift=True):
    """
    Total LJ potential energy, forces and virial for N atoms in a cubic periodic box.

    Each pair i < j is counted once. Distances use the minimum image, which
    requires rc <= L / 2.

    Returns
    -------
    U : float              total potential energy (epsilon)
    F : (N, 3) array       force on each atom (epsilon / sigma)
    W : float              virial sum_{i<j} r_ij . f_ij, used for the pressure
    """
    if rc is not None and rc > L / 2:
        raise ValueError(f"cutoff rc = {rc} is larger than half the box (L/2 = {L/2:.3f})")
    N = len(pos)
    i, j = np.triu_indices(N, k=1)                       # every pair once
    dr = minimum_image(pos[i] - pos[j], L)               # r_i - r_j, shape (Npairs, 3)
    r2 = np.einsum("ij,ij->i", dr, dr)
    if rc is not None:
        keep = r2 < rc * rc
        i, j, dr, r2 = i[keep], j[keep], dr[keep], r2[keep]
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    U = np.sum(4.0 * (inv6 ** 2 - inv6))
    if rc is not None and shift:
        U -= len(r2) * 4.0 * (rc ** -12 - rc ** -6)
    # f_ij = -du/dr * (dr / r) = 24 (2/r^12 - 1/r^6) / r^2 * dr
    fmag_over_r = 24.0 * (2.0 * inv6 ** 2 - inv6) * inv2
    fij = fmag_over_r[:, None] * dr
    F = np.zeros_like(pos)
    np.add.at(F, i, fij)
    np.add.at(F, j, -fij)
    W = np.sum(fmag_over_r * r2)
    return U, F, W


def pressure(N, L, T_kin, W):
    """Virial pressure P = rho T + W / (3 V) in reduced units (epsilon / sigma^3)."""
    V = L ** 3
    return N * T_kin / V + W / (3.0 * V)


def kinetic_energy(vel):
    """K = sum_i (1/2) m v_i^2 with m = 1."""
    return 0.5 * np.sum(vel * vel)


def instantaneous_temperature(vel):
    """T_kin = 2 K / (3 (N - 1)): 3 degrees of freedom per atom, minus the removed centre-of-mass motion."""
    N = len(vel)
    return 2.0 * kinetic_energy(vel) / (3.0 * (N - 1))


# ---------------------------------------------------------------------------
# Integrators
# ---------------------------------------------------------------------------
def baoab_step(pos, vel, F, L, dt, T, gamma, rng, rc=2.5, shift=True):
    """
    One BAOAB Langevin step (Leimkuhler & Matthews). Mass m = 1.

        B: half kick       v <- v + (dt/2) F
        A: half drift      x <- x + (dt/2) v
        O: friction+noise  v <- c1 v + c2 xi,  c1 = exp(-gamma dt), c2 = sqrt((1 - c1^2) T)
        A: half drift      x <- x + (dt/2) v
        (new forces)
        B: half kick       v <- v + (dt/2) F

    gamma is the friction coefficient (1/tau). With gamma = 0 this reduces to
    velocity Verlet (constant energy, NVE).

    The random kicks have their mean removed, so the total momentum stays zero
    (start from init_velocities, which removes it). Otherwise the centre of
    mass of the whole box random-walks with D_com = T / (N gamma), which adds
    to every atom's MSD and makes a crystal look as if it diffuses. The
    temperature uses 3(N - 1) degrees of freedom for the same reason.
    """
    vel = vel + 0.5 * dt * F
    pos = pos + 0.5 * dt * vel
    if gamma > 0:
        c1 = np.exp(-gamma * dt)
        c2 = np.sqrt((1.0 - c1 * c1) * T)
        kick = c2 * rng.standard_normal(vel.shape)
        kick -= kick.mean(axis=0)        # no net kick: the box's centre of mass does not diffuse
        vel = c1 * vel + kick
    pos = pos + 0.5 * dt * vel
    U, F, W = lj_energy_forces(pos, L, rc=rc, shift=shift)
    vel = vel + 0.5 * dt * F
    return pos, vel, F, U, W


def run(pos, vel, L, n_steps, dt=0.005, T=1.0, gamma=1.0, rc=2.5, shift=True,
        save_every=10, seed=None, progress=False):
    """
    Run Langevin (gamma > 0) or constant-energy (gamma = 0) MD.

    Returns a dict of numpy arrays sampled every `save_every` steps:
        't'    time (tau)
        'pos'  unwrapped positions, shape (n_frames, N, 3)
        'U', 'K', 'E'   potential, kinetic, total energy (epsilon)
        'T'    instantaneous temperature
        'P'    virial pressure
    plus 'L', 'dt', 'save_every' and the final 'vel'.
    """
    rng = np.random.default_rng(seed)
    N = len(pos)
    U, F, W = lj_energy_forces(pos, L, rc=rc, shift=shift)
    n_frames = n_steps // save_every + 1
    out = {k: np.empty(n_frames) for k in ("t", "U", "K", "E", "T", "P")}
    out["pos"] = np.empty((n_frames, N, 3))

    def record(k, step):
        K = kinetic_energy(vel)
        Tk = 2.0 * K / (3.0 * (N - 1))
        out["t"][k] = step * dt
        out["pos"][k] = pos
        out["U"][k], out["K"][k], out["E"][k] = U, K, U + K
        out["T"][k] = Tk
        out["P"][k] = pressure(N, L, Tk, W)

    record(0, 0)
    frame = 1
    for step in range(1, n_steps + 1):
        pos, vel, F, U, W = baoab_step(pos, vel, F, L, dt, T, gamma, rng, rc=rc, shift=shift)
        if step % save_every == 0:
            record(frame, step)
            frame += 1
            if progress and frame % max(1, n_frames // 10) == 0:
                print(f"step {step}/{n_steps}", flush=True)
    out.update(L=L, dt=dt, save_every=save_every, vel=vel)
    return out


# ---------------------------------------------------------------------------
# Structure: radial distribution function
# ---------------------------------------------------------------------------
def rdf(traj_pos, L, n_bins=100, r_max=None):
    """
    Radial distribution function g(r) averaged over frames.

    g(r) = (number of neighbours in a shell [r, r+dr]) / (number expected in that
    shell for an ideal gas at the same density). g -> 1 at large r in a liquid
    or gas; sharp, persistent peaks indicate a crystal.

    traj_pos has shape (n_frames, N, 3) or (N, 3). Returns (r, g) with r the
    bin centres (sigma).
    """
    traj_pos = np.asarray(traj_pos, dtype=float)
    if traj_pos.ndim == 2:
        traj_pos = traj_pos[None]
    n_frames, N, _ = traj_pos.shape
    r_max = L / 2 if r_max is None else r_max
    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins)
    i, j = np.triu_indices(N, k=1)
    for frame in traj_pos:
        dr = minimum_image(frame[i] - frame[j], L)
        r = np.sqrt(np.einsum("ij,ij->i", dr, dr))
        counts += np.histogram(r, bins=edges)[0]
    rho = N / L ** 3
    shell_volume = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = 0.5 * N * rho * shell_volume                 # pairs expected per shell (each pair once)
    g = counts / (n_frames * ideal)
    return 0.5 * (edges[1:] + edges[:-1]), g


# ---------------------------------------------------------------------------
# Dynamics: mean squared displacement and diffusion
# ---------------------------------------------------------------------------
def msd(traj_pos, max_lag=None, remove_com=True):
    """
    Mean squared displacement, averaged over atoms and over all time origins.

    MSD(lag) = < |r_i(t0 + lag) - r_i(t0)|^2 >   (sigma^2)

    traj_pos must be *unwrapped*. With remove_com=True (default) the
    centre-of-mass displacement of the whole box is subtracted first, so that
    only motion of atoms relative to each other counts. Returns an array
    indexed by lag in frames.
    """
    traj_pos = np.asarray(traj_pos, dtype=float)
    if remove_com:
        traj_pos = traj_pos - traj_pos.mean(axis=1, keepdims=True)
    n_frames = len(traj_pos)
    max_lag = n_frames - 1 if max_lag is None else max_lag
    out = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        d = traj_pos[lag:] - traj_pos[:-lag]
        out[lag] = np.mean(np.sum(d * d, axis=-1))
    return out


def diffusion_coefficient(msd_values, dt_frame, fit_start, fit_stop):
    """
    D from the slope of the MSD: in 3-D, MSD(t) = 6 D t at long times
    (2 D t per dimension, times 3 dimensions).

    fit_start, fit_stop are lag indices (frames) bounding the linear region.
    Returns D in sigma^2 / tau.
    """
    lags = np.arange(fit_start, fit_stop) * dt_frame
    slope = np.polyfit(lags, msd_values[fit_start:fit_stop], 1)[0]
    return slope / 6.0


def diffusion_with_error(traj_pos, dt_frame, n_blocks=5, fit_frac=(0.1, 0.5)):
    """
    D with a block-averaged standard error: split the trajectory into n_blocks
    consecutive pieces, compute D in each from its own MSD, and report the mean
    and standard error of the mean (std / sqrt(n_blocks)).

    fit_frac gives the MSD fit window as fractions of the block length.
    Returns (D_mean, D_sem, D_blocks).
    """
    n = len(traj_pos) // n_blocks
    lo, hi = max(1, int(fit_frac[0] * n)), max(2, int(fit_frac[1] * n))
    Ds = []
    for b in range(n_blocks):
        block = traj_pos[b * n:(b + 1) * n]
        m = msd(block, max_lag=hi)
        Ds.append(diffusion_coefficient(m, dt_frame, lo, hi))
    Ds = np.array(Ds)
    return Ds.mean(), Ds.std(ddof=1) / np.sqrt(n_blocks), Ds


# ---------------------------------------------------------------------------
# Statistics: block averaging and autocorrelation
# ---------------------------------------------------------------------------
def naive_sem(x):
    """Standard error of the mean assuming independent samples: sigma / sqrt(N)."""
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(len(x))


def block_average(x, n_blocks):
    """
    Block average: split x into n_blocks consecutive blocks, average each block,
    and take the spread of the block means.

        SEM = std(block means) / sqrt(n_blocks)

    If blocks are longer than the correlation time, block means are nearly
    independent and this SEM is honest. Returns (mean, sem).
    """
    x = np.asarray(x, dtype=float)
    b = len(x) // n_blocks
    means = x[: b * n_blocks].reshape(n_blocks, b).mean(axis=1)
    return means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)


def block_sem_curve(x, min_blocks=4):
    """
    SEM as a function of block length (block lengths 1, 2, 4, ... samples).
    The SEM rises and then levels off once blocks exceed the correlation time;
    the plateau value is the error bar to report.

    Returns (block_lengths, sems).
    """
    x = np.asarray(x, dtype=float)
    lengths, sems = [], []
    b = 1
    while len(x) // b >= min_blocks:
        n_blocks = len(x) // b
        lengths.append(b)
        sems.append(block_average(x, n_blocks)[1])
        b *= 2
    return np.array(lengths), np.array(sems)


def autocorrelation(x, max_lag=None):
    """Normalized autocorrelation function C(k) = <dx_t dx_{t+k}> / <dx^2>, k in samples."""
    x = np.asarray(x, dtype=float)
    dx = x - x.mean()
    n = len(dx)
    max_lag = n // 2 if max_lag is None else max_lag
    f = np.fft.rfft(dx, n=2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= (n - np.arange(n))                            # unbiased: average over available pairs
    acf /= acf[0]
    return acf[: max_lag + 1]


def integrated_autocorrelation_time(x, c=5.0):
    """
    Integrated autocorrelation time tau_corr in units of the sampling interval,

        tau_corr = 1/2 + sum_{k>=1} C(k),

    summed up to the first window M with M >= c tau_corr (Sokal's automatic
    window). Independent samples give tau_corr = 1/2. The effective number of
    independent samples is N_eff = N / (2 tau_corr), and SEM = std / sqrt(N_eff).
    """
    acf = autocorrelation(x)
    tau = 0.5
    for M in range(1, len(acf)):
        tau += acf[M]
        if M >= c * tau:
            break
    return tau


def effective_sample_size(x):
    """N_eff = N / (2 tau_corr)."""
    return len(x) / (2.0 * integrated_autocorrelation_time(x))
