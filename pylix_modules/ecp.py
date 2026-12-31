# -*- coding: utf-8 -*-
"""
Electron channelling patterns: the backscattered intensity from a perfect
crystal in an SEM as the direction of the beam changes.

Electrons that leave the crystal soon after one large-angle collision with an
atom carry the contrast.  The probability of a collision is proportional to Z^2
and to the intensity of the electron wave at the atoms, smeared by their thermal
vibration (see Picard et al., Ultramicroscopy 146, 71 (2014); Pascal et al.,
Materials Today: Proceedings 5, 14652 (2018)).  The wave comes from the same
structure matrix as LACBED patterns, at all depths in the crystal.
Electrons that have left the wave by thermal diffuse scattering are taken to
have a uniform intensity.  So the yield, relative to a crystal without any
channelling, is

    1 + integral of w(z) psi* (P - 1) psi dz

P is the matrix of the atoms and w(z) = exp(-z/depth)/depth the probability that
an electron scattered back at the depth z reaches the detector with its
contrast.  The mean depth is calculated (mean_depth) or a setting.  Depths are
measured along the beam.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from skimage.io import imsave
from pylix_modules import pylix as px
from pylix_modules import simulate as sim

G_LIMIT = 2.0  # 1/Angstrom, the largest |g| if g_limit = 0
STRONG = 0.3  # beams with a larger (potential / deviation) are strong
WEAK = (0.02, 0.005)  # and between these limits weak, for ecp_accuracy = 0 and 1.
#   All others are a correction, each on its own
LARGE = 0.2  # as STRONG, for the waves that weak beams form together
BLOCK = 0.6  # degrees, the distance between the parts that have the same beams


def valence_electrons(z):
    """
    Number of valence electrons of an element, as counted for inelastic mean
    free paths: all outside the noble gas core and full p, d and f shells below
    them, but with the d electrons of groups 11 and 12, and 9 for lanthanides
    """
    if 57 <= z <= 71:
        return 9
    n = z - max((core for core in (0, 2, 10, 18, 36, 54, 86) if core < z))
    if z > 71 and z <= 86:
        n -= 14
    return n - 10 if n > 12 else n


def inelastic_mean_free_path(energy, atoms, volume):
    """
    TPP-2M formula, in Angstroms, for an energy in keV and atoms = [(Z, number
    in the cell)] (Tanuma, Powell & Penn, Surf. Interface Anal. 21, 165 (1994);
    43, 689 (2011) for the relativistic form).  A band gap would change it very
    little and is left out
    """
    mass = 0
    for z, number in atoms:  # from the line of stability, good enough here
        a = 2.0 * z
        for _ in range(20):
            a = z * (1.98 + 0.0155 * a**(2/3))
        mass += number * (1.0 if z == 1 else a)
    rho = 1.66054 * mass / volume  # g/cm^3
    n = sum(number * valence_electrons(z) for z, number in atoms) / volume
    plasmon = 37.13 * np.sqrt(n)  # eV
    u = plasmon**2 / 829.4
    beta = -0.10 + 0.944 / plasmon + 0.069 * rho**0.1
    ev = 1000 * energy
    alpha = (1 + ev / 1021999) / (1 + ev / 510999)**2
    return alpha * ev / (plasmon**2 * (
        beta * np.log(0.191 / np.sqrt(rho) * alpha * ev)
        - (1.97 - 0.91*u) / ev + (53.4 - 20.8*u) / ev**2))


def turn(w, cosine, rng):
    """unit vectors [n, 3] after scattering by angles with these cosines"""
    phi = 2 * np.pi * rng.random(len(w))
    sine = np.sqrt(np.clip(1 - cosine**2, 0, 1))
    p, q = sine * np.cos(phi), sine * np.sin(phi)
    x, y, z = w.T
    # two vectors at right angles to w (Duff et al., J. Comput. Graph. Tech. 6, 2017)
    sign = np.where(z < 0, -1.0, 1.0)
    a = -1 / (sign + z)
    b = x * y * a
    return np.column_stack((
        cosine * x + p * (1 + sign * x**2 * a) + q * b,
        cosine * y + p * sign * b + q * (sign + y**2 * a),
        cosine * z - p * sign * x - q * y))


def escaped_energy(depth, direction, energy, atoms, volume, rng):
    """
    Monte Carlo simulation of electrons that start at some depths [n], below
    the surface z = 0, in the given directions [n, 3].  Returns the energy with
    which each leaves the surface, 0 if it does not (or below 20 % of its energy).  Single scattering with
    screened Rutherford cross sections, and Bethe energy loss (D. C. Joy, Monte
    Carlo Modeling for Electron Microscopy and Microanalysis, 1995)
    """
    z_atom = np.array([a[0] for a in atoms], float)
    number = np.array([a[1] for a in atoms]) / volume  # per Angstrom^3
    mean = 1e-3 * (9.76 * z_atom + 58.5 / z_atom**0.19)
    result = np.zeros(len(depth))
    index = np.arange(len(depth))
    e = np.full(len(depth), float(energy))
    z, w = depth.astype(float), direction.copy()
    while len(index):
        screen = 3.4e-3 * z_atom**0.67 / e[:, None]
        rate = number * 5.21e-5 * (z_atom / e[:, None])**2 * 4 * np.pi \
            / (screen * (1 + screen)) * ((e + 511) / (e + 1024))[:, None]**2
        total = np.cumsum(rate, axis=1)
        loss = (1.3035e-3 * number * z_atom / e[:, None] * np.log(
            1.166 * (e[:, None] + 0.85 * mean) / mean)).sum(axis=1)
        step = rng.exponential(size=len(index)) / total[:, -1]
        after = z + w[:, 2] * step
        out = after < 0
        left = e[out] + loss[out] * z[out] / w[out, 2]
        result[index[out]] = np.where(left > 0.2 * energy, left, 0)
        e = e - loss * step
        # the loss per length only increases, so the others can't return
        go = ~out & (e > 0.2 * energy) & (after * loss < e - 0.2 * energy)
        kind = np.argmax(total[go] > (rng.random(len(index)) * total[:, -1])[go, None],
                         axis=1)
        index, z, w, e = index[go], after[go], w[go], e[go]
        a = 3.4e-3 * z_atom[kind]**0.67 / e
        r = rng.random(len(index))
        w = turn(w, 1 - 2 * a * r / (1 + a - r), rng)
    return result


def mean_depth(here, electrons=2000):
    """
    Mean depth, along the beam in Angstroms, of the collisions that give the
    contrast.  An electron can take part until its first inelastic collision, so
    the weight of the depth z is exp(-z/inelastic mean free path), times the
    additional energy that leaves the crystal if there is a large-angle
    collision (> 60 degrees) at z.
    """
    xtal, basis, cell, _, bloch, _, rc = here
    atoms = {}
    for i in cell.basis_atom_index:
        z = int(basis.atomic_number[i])
        atoms[z] = atoms.get(z, 0) + basis.occupancy[i]
    atoms = [(z, n) for z, n in atoms.items() if n > 0]
    energy = rc.accelerating_voltage_kv
    free = inelastic_mean_free_path(energy, atoms, xtal.cell_volume)
    rng = np.random.default_rng(1)  # the same result every time
    z = np.linspace(0, 8, 17) * free
    # z is along the beam; the direction of the beam relative to the surface
    cosine = min(xtal.norm_dir_m[2] / np.linalg.norm(xtal.norm_dir_m), 1.0)
    start = np.repeat(z, electrons) * cosine
    beam = np.tile([np.sqrt(1 - cosine**2), 0, cosine], (len(start), 1))
    # Rutherford scattering by more than 60 degrees
    large = turn(beam, 1 - 2 / rng.uniform(1, 4, len(start)), rng)
    signal = [escaped_energy(start, w, energy, atoms, xtal.cell_volume,
                             rng).reshape(-1, electrons).mean(axis=1)
              for w in (large, beam)]
    weight = np.maximum(signal[0] - signal[1], 0) * np.exp(-z / free)
    depth = np.trapezoid(weight * z, z) / np.trapezoid(weight, z)
    print(f"  Inelastic mean free path {free/10:.1f} nm, mean depth of the "
          f"contrast {depth/10:.1f} nm")
    return depth


def directions(bloch, rc):
    """
    Wave vectors of all pixels [n_pix**2, 3], in the microscope frame.  The
    tangent of the tilt is linear across the pattern, as in the SEM.  The first
    row is at the top, where the beam is tilted towards x_direction, and y is
    to the right.
    """
    up, right = sim.pixel_positions(2 * rc.image_radius) \
        * np.tan(np.radians(rc.ecp_angle))
    k = np.stack((up, right, np.ones_like(up)), axis=-1).reshape(-1, 3)
    return k * bloch.big_k_mag / np.linalg.norm(k, axis=1, keepdims=True)


def deviations(bloch, k):
    """deviation parameters (K^2 - |K+g|^2)/2K [len(k), n_hkl]"""
    return -(k @ bloch.g_pool.T + bloch.g_pool_mag**2 / 2) / bloch.big_k_mag


def choose_pool(xtal, basis, cell, bloch, rc):
    """
    All reflections up to the largest |g|, and for each bloch.strength, the
    largest potential that atoms could give together.  (With the potential itself
    forbidden reflections would be left out.)
    """
    basis_g = np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    limit = rc.g_limit or 2 * np.pi * G_LIMIT
    most = np.ceil(limit * np.linalg.norm(
        [xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m], axis=1) / (2*np.pi)).astype(int)
    hkl = np.stack(np.meshgrid(*[np.arange(-n, n+1) for n in most],
                               indexing='ij'), axis=-1).reshape(-1, 3)
    pure = np.all(np.abs(xtal.symmetry_matrix - np.eye(3)) < 1e-6, axis=(1, 2))
    phase = hkl @ xtal.symmetry_vector[pure].T
    hkl = hkl[np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1)]
    size = np.linalg.norm(hkl @ basis_g, axis=1)
    hkl = hkl[size <= limit]
    hkl = hkl[np.argsort(np.round(size[size <= limit], 6), kind='stable')]
    bloch.g_pool = hkl @ basis_g
    bloch.g_pool_mag = np.linalg.norm(bloch.g_pool, axis=1)

    total = np.zeros(len(hkl))
    for i in range(basis.n_atoms):
        f = px.scattering_factor(xtal, basis, rc, bloch.g_pool_mag, i)
        for j in np.flatnonzero(cell.basis_atom_index == i):
            total += basis.occupancy[i] * np.abs(f) * np.exp(-np.einsum(
                'ij,jk,ik->i', bloch.g_pool, cell.u_aniso_m[j], bloch.g_pool) / 2)
    bloch.strength = 2 * np.pi * bloch.relativistic_correction * total \
        / (xtal.cell_volume * bloch.big_k_mag)
    bloch.hkl_indices, bloch.n_hkl = hkl, len(hkl)


class Differences:
    """The matrices of g-h, for any list of beams, from a table of all g-h"""

    def __init__(self, xtal, basis, cell, bloch, rc):
        h = bloch.hkl_indices
        self.most = 2 * np.abs(h).max(axis=0)
        shape = 2 * self.most + 1
        every = np.stack(np.meshgrid(*[np.arange(-n, n+1) for n in self.most],
                                     indexing='ij'), axis=-1).reshape(-1, 3)
        elastic, absorbed = px.structure_factors(xtal, basis, cell, rc, every,
                                                 bloch.electron_velocity)
        if rc.absorption_method == 1:  # proportional model
            absorbed = 0.01 * rc.absorption_per * elastic
        self.potential = ((elastic + 1j * absorbed) * 2 * np.pi
                          * bloch.relativistic_correction
                          / (xtal.cell_volume * bloch.big_k_mag)).reshape(shape)
        self.potential[tuple(self.most)] = 1j * self.potential[
            tuple(self.most)].imag  # the mean inner potential is already in K
        self.elastic = ((self.potential + self.potential[::-1, ::-1, ::-1].conj())
                        / 2).astype(np.complex64)
        self.weak = WEAK[rc.ecp_accuracy]
        # the atoms: Z^2, smeared by their vibrations
        g = every @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
        atoms, sum_z = np.zeros(len(g), complex), 0.0
        for j, i in enumerate(cell.basis_atom_index):
            z = basis.occupancy[i] * basis.atomic_number[i]**2
            sum_z += z
            atoms += z * np.exp(-1j * (g @ cell.atom_coordinate[j]) - np.einsum(
                'ij,jk,ik->i', g, cell.u_aniso_m[j], g) / 2)
        self.atoms = (atoms / sum_z).reshape(shape).astype(np.complex64)

    def __call__(self, table, first, second):
        """the matrix for two lists of indices [n, 3]"""
        d = first[:, None] - second[None] + self.most
        return table[d[..., 0], d[..., 1], d[..., 2]]


class Block:
    """
    Everything that directions that are close together have in common.

    Strong beams are included fully.  The others are replaced by the waves
    (modes) that they form together, the eigenvectors of their part of the
    structure matrix.  A mode with an eigenvalue near zero is close to a Bragg
    condition, even if none of its beams is, and is included fully as well.  The
    rest are a perturbation with two parts.  They follow the strong waves, psi_w
    = t psi_s, and since they are zero at the surface there is also a part -t
    psi_s(0) that goes on by itself.

    There are thousands of even weaker beams.  Each follows the other waves by
    itself, and mostly changes the level of the yield (see correct).
    """

    def __init__(self, xtal, bloch, table, k, depths):
        s = deviations(bloch, k)
        s[:, 0] = 0
        smallest = np.where((s.min(axis=0) < 0) & (s.max(axis=0) > 0), 0,
                            np.abs(s).min(axis=0))
        strong = bloch.strength > STRONG * smallest
        strong[0] = True
        weak = ~strong & (bloch.strength > table.weak * smallest)
        n = np.count_nonzero(strong)
        beams = np.concatenate((np.flatnonzero(strong), np.flatnonzero(weak)))
        # m is the correction for an inclined surface, as in simulate.propagate
        middle = k.mean(axis=0)
        m = 1 / np.sqrt(1 + bloch.g_pool[beams] @ xtal.norm_dir_m
                        / (middle @ xtal.norm_dir_m))
        self.s = (s[:, beams] * m**2).astype(np.float32)  # [len(k), n_beams]
        self.middle = self.s.mean(axis=0)
        h = bloch.hkl_indices[beams]
        v = (m[:, None] * table(table.potential, h, h) * m).astype(np.complex64)
        atoms = (m[:, None] * table(table.atoms, h, h) * m).astype(np.complex64)
        atoms[np.arange(len(h)), np.arange(len(h))] -= 1
        absorbed = (v - v.conj().T) / 2j
        v = (v + v.conj().T) / 2

        value, mode = np.linalg.eigh(v[n:, n:] + np.diag(self.middle[n:]))
        couple = mode.conj().T @ v[n:, :n]
        near = np.linalg.norm(couple, axis=1) > LARGE * np.abs(value)
        far, value_far = mode[:, ~near], value[~near]
        self.t = -couple[~near] / value_far[:, None]
        self.n = n + np.count_nonzero(near)
        both = np.zeros((len(h), self.n), np.complex64)
        both[:n, :n] = np.eye(n)
        both[n:, :n] = far @ self.t
        both[n:, n:] = mode[:, near]
        self.t = np.hstack((self.t, np.zeros((len(self.t), self.n - n), self.t.dtype)))
        self.both, self.back = both, both.conj().T
        self.norm = self.back @ both
        self.potential = self.back[:, :n] @ v[:n] @ both \
            + self.back[:, n:] @ (v[n:] @ both) + self.back @ (absorbed @ both) * 1j \
            + self.back @ (self.middle[:, None] * both)
        side = atoms @ both
        self.atoms = self.back @ side
        # the part that goes on by itself
        self.depths = depths
        self.side = side[n:].conj().T @ far
        self.value = value_far + 1j * np.einsum(
            'ij,ij->j', far.conj(), absorbed[n:, n:] @ far).real
        q = far.conj().T @ (atoms[n:, n:] @ far)
        change = 1j * (self.value - self.value.conj()[:, None])
        self.free = [(q / (1 - depth * change)).astype(np.complex64)
                     for depth in depths]
        self.correct(xtal, bloch, table, s, middle, beams, m)

    def correct(self, xtal, bloch, table, s, middle, beams, m):
        """
        Adds the beams that are not in the list beams: the wave is
        -(potential from the other waves) / (deviation parameter)
        """
        rest = np.ones(bloch.n_hkl, bool)
        rest[beams] = False
        waves, h = m[:, None] * self.both, bloch.hkl_indices[beams]
        # in parts, since the matrices can be very large
        for part in np.array_split(np.flatnonzero(rest), rest.sum() // 500 + 1):
            m = 1 / np.sqrt(1 + bloch.g_pool[part] @ xtal.norm_dir_m
                            / (middle @ xtal.norm_dir_m))[:, None]
            h_part = bloch.hkl_indices[part]
            v = (m * (table(table.elastic, h_part, h) @ waves)).astype(np.complex64)
            t = -v / (s[:, part].mean(axis=0)[:, None] * m**2).astype(np.float32)
            atoms = m * (table(table.atoms, h_part, h) @ waves)
            change = (t.conj().T @ atoms).astype(np.complex64)
            self.atoms += change + change.conj().T
            self.potential += v.conj().T @ t
            self.norm += t.conj().T @ t

    def channelling(self, j):
        """
        Yield for direction number j of the block [n_depths].  With the
        eigenvectors of the structure matrix the integral over the depth is exact.
        """
        matrix = self.potential + (self.back * (self.s[j] - self.middle)) @ self.both
        start = np.zeros((self.n, 1), np.complex64)
        start[0] = 1
        solved = np.linalg.solve(self.norm, np.hstack((matrix, start)))
        gamma, c = np.linalg.eig(solved[:, :-1])
        start = solved[:, -1]
        a = np.linalg.solve(c, start)
        back = (c * a).conj().T
        q = back @ self.atoms @ (c * a)
        change = 1j * (gamma - gamma.conj()[:, None])
        free = -self.t @ start
        q_f = (back @ self.side) * free
        change_f = 1j * (self.value - gamma.conj()[:, None])
        return np.array([
            1 + (q / (1 - depth * change)).sum().real
            + 2 * (q_f / (1 - depth * change_f)).sum().real
            + (free.conj() @ self.free[i] @ free).real
            for i, depth in enumerate(self.depths)])


def one_block(xtal, bloch, table, k, depths):
    """
    Yield [n_depths, len(k)] for some wave vectors that are close together, and
    the number of waves that are included fully
    """
    block = Block(xtal, bloch, table, k, depths)
    return np.array([block.channelling(j) for j in range(len(k))]).T, block.n


def different_pixels(xtal, n_pix):
    """
    The pixels to calculate, and for every pixel the number of its equivalent
    in this list, from the crystal symmetry that keeps the beam direction and
    the surface normal
    """
    index = np.arange(n_pix**2)
    c = (n_pix - 1) / 2
    x, y = c - index // n_pix, index % n_pix - c  # x is up
    best = index.copy()
    for R, _ in sim.beam_symmetries(xtal)[1:]:
        u, v = np.round(R[:2, :2] @ np.array([x, y]) * 2) / 2
        best = np.minimum(best, ((c - u) * n_pix + v + c).astype(int))
    return np.unique(best, return_inverse=True)


def prepare(here):
    """wave vectors of the pixels, the beams, and the tables of g-h"""
    xtal, basis, cell, _, bloch, _, rc = here
    sim.prepare_crystal(xtal, basis, cell, bloch, rc)
    k = directions(bloch, rc)
    if (k @ xtal.norm_dir_m).min() < 0.3 * bloch.big_k_mag:
        raise ValueError("The surface is almost parallel to the beam, which this "
                         "calculation can't do.  Check normal in felix.inp (it "
                         "points the same way as the beam)")
    choose_pool(xtal, basis, cell, bloch, rc)
    return k, Differences(xtal, basis, cell, bloch, rc)


def overlapping_blocks(pixels, n_pix, size):
    """
    Blocks of pixels, each with a border of half its size that it shares with
    the next ones: a list of (which of the pixels, their weights).  The weights of
    a pixel add up to 1 and change gradually, so blocks have no visible edges.
    """
    place = [(pixels // n_pix + 0.5) / size, (pixels % n_pix + 0.5) / size]
    count = int(np.ceil(n_pix / size))
    weight = []
    for x in place:
        w = np.clip(1.5 - 2 * np.abs(x[:, None] - np.arange(count) - 0.5), 0, 1)
        weight.append(w / w.sum(axis=1, keepdims=True))
    parts = []
    for i in range(count):
        for j in range(count):
            w = weight[0][:, i] * weight[1][:, j]
            if np.any(w > 0):
                parts.append((np.flatnonzero(w > 0), w[w > 0]))
    return parts


def simulate(here):
    """
    Channelling patterns [n_depths, n_pix, n_pix], 1 = no channelling
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    k, table = prepare(here)
    n_pix = 2 * rc.image_radius
    depths = np.ravel(rc.ecp_depth).astype(float)
    if np.any(depths == 0):  # to be calculated
        depths[depths == 0] = np.round(mean_depth(here))
        rc.ecp_depth = depths
    pixels, back = different_pixels(xtal, n_pix)
    size = max(int(n_pix * BLOCK / (2 * rc.ecp_angle)), 1)
    parts = overlapping_blocks(pixels, n_pix, size)
    result, beams = np.zeros((len(depths), len(pixels))), []

    def run(part):
        return one_block(xtal, bloch, table, k[pixels[part[0]]], depths)

    workers = max((os.cpu_count() or 2) // 2, 1)
    with sim.threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        for (which, weight), (found, n) in zip(parts, pool.map(run, parts)):
            result[:, which] += weight * found
            beams.append(n)
    print(f"  Beam pool: {bloch.n_hkl} reflexions, {min(beams)} to {max(beams)} "
          "strong beams in different parts of the pattern")
    print(f"  {len(pixels)} of {n_pix**2} pixels are different by symmetry")
    images = result[:, back.ravel()].reshape(len(depths), n_pix, n_pix)
    if rc.ecp_blur > 0:  # the range of angles in the beam
        images = gaussian_filter(images, (0, *[
            rc.ecp_blur * n_pix / (2 * rc.ecp_angle)] * 2), mode='nearest')
    return images


def strongest_bands(bloch, table, rc, number=12):
    """
    Indices of the bands to label: the lowest order with a clear structure
    factor of each row through 000, the strongest first
    """
    v = np.abs(table(table.potential, bloch.hkl_indices, np.zeros((1, 3), int))[:, 0])
    # the centre line of the band has to be in the pattern
    found = []
    edge = np.tan(np.radians(rc.ecp_angle))
    for i in np.argsort(-v):
        h, g = bloch.hkl_indices[i], bloch.g_pool[i]
        if i == 0 or v[i] < 0.1 * v[1:].max() or len(found) == number:
            continue
        if any(not np.any(np.cross(h, other)) for other in found):
            continue
        if abs(g[2]) < 0.9 * edge * np.linalg.norm(g[:2]):
            found.append(h if tuple(h) > (0, 0, 0) else -h)
    return found


def draw(ax, image, angle, bands=(), xtal=None, bloch=None):
    """a pattern with axes in degrees, and the edges of some bands"""
    t = np.tan(np.radians(angle))
    low, high = np.percentile(image, (0.5, 99.5))
    ax.imshow(image, cmap='gray', vmin=low, vmax=high, extent=(-t, t, -t, t))
    step = next(x for x in (0.5, 1, 2, 5, 10, 20) if angle / x <= 5)
    ticks = np.arange(-int(angle / step), int(angle / step) + 1) * step
    ax.set_xticks(np.tan(np.radians(ticks)), [f"{x:g}" for x in ticks])
    ax.set_yticks(np.tan(np.radians(ticks)), [f"{x:g}" for x in ticks])
    ax.set_xlabel("Tilt of the beam, degrees")
    x = np.linspace(-t, t, 400)
    used = []
    for n, h in enumerate(bands):
        g = h @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
        colour = f"C{n % 10}"
        for sign in (1, -1):
            # k.g = -g^2/2 for g and -g, with k = K (up, right, 1)/length
            up, right = np.meshgrid(x, x, indexing='ij')
            f = (up * g[0] + right * g[1] + g[2]) * sign * bloch.big_k_mag \
                / np.sqrt(up**2 + right**2 + 1) + g @ g / 2
            line = ax.contour(x, x, f, [0], colors=colour, linewidths=0.7)
            inside = [p for s in line.allsegs[0] for p in s
                      if np.abs(p).max() < 0.93 * t]
            if not inside:
                continue
            # the place furthest from the other labels
            far = [min((np.hypot(*(p - q)) for q in used), default=np.hypot(*p))
                   for p in inside]
            place = inside[int(np.argmax(far))]
            used.append(place)
            ax.text(*place, px.hkl_string(h * -sign), color=colour, fontsize=7,
                    ha='center', va='center', clip_on=True,
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.8))


def save(here, images, table):
    """*_ecp_*.tif with the yield, .png pictures with and without indices"""
    xtal, bloch, rc = here[0], here[4], here[6]
    name, folder = sim.output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    zone = "".join(str(int(x)) for x in rc.incident_beam_direction)
    bands = strongest_bands(bloch, table, rc)
    paths = []
    for depth, image in zip(np.ravel(rc.ecp_depth), images):
        path = os.path.join(folder, f"{name}_ecp_{zone}_"
                            f"{rc.accelerating_voltage_kv:g}kV_{depth/10:g}nm")
        imsave(path + ".tif", image.astype(np.float32), check_contrast=False)
        fig = Figure(figsize=(13, 6.8), layout='constrained')
        ax = fig.subplots(1, 2)
        draw(ax[0], image, rc.ecp_angle)
        draw(ax[1], image, rc.ecp_angle, bands, xtal, bloch)
        fig.suptitle(f"{name} [{zone}], {rc.accelerating_voltage_kv:g} kV, mean "
                     f"depth {depth/10:g} nm, yield {image.min():.2f} to "
                     f"{image.max():.2f}")
        fig.savefig(path + ".png", dpi=150)
        paths.append(path)
    print(f"Patterns saved in {folder}")
    return paths


def run(here):
    """the whole calculation, for ecp = 1 in felix.inp"""
    xtal, rc = here[0], here[6]
    start = time.time()
    print(f"Channelling pattern at {rc.accelerating_voltage_kv:g} kV, "
          f"+/- {rc.ecp_angle:g} degrees")
    images = simulate(here)
    for depth, image in zip(np.ravel(rc.ecp_depth), images):
        print(f"  Mean depth {depth/10:g} nm: yield {image.min():.3f} to "
              f"{image.max():.3f}, standard deviation {image.std():.3f}")
    print(f"  {time.time() - start:.1f} s")
    save(here, images, Differences(*here[:3], here[4], rc))
    return images
