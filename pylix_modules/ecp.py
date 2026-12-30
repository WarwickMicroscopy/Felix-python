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
contrast.  The mean depth is a setting, it is not calculated from the energy
loss.  Depths are measured along the beam.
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
STRONG = 0.15  # beams with a larger (potential / deviation) are strong
WEAK = 0.005  # and between these two limits a perturbation.  Fewer beams than
#   this lose fine lines: see test_ecp.py for the accuracy
LARGE = 0.4  # a weak beam with a larger amplitude than this becomes strong
BLOCK = 0.6  # degrees, the size of the parts that have the same beams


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


def choose_pool(xtal, basis, cell, bloch, rc, k):
    """
    The reflections that matter somewhere in the pattern, and for each
    bloch.strength, the largest potential that atoms could give together.  (With
    the potential itself forbidden reflections would be left out.)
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
    strength = 2 * np.pi * bloch.relativistic_correction * total \
        / (xtal.cell_volume * bloch.big_k_mag)
    n = 2 * rc.image_radius  # a coarse grid of directions, with the edges
    some = np.unique(np.linspace(0, n - 1, 25).astype(int))
    s = deviations(bloch, k.reshape(n, n, 3)[np.ix_(some, some)].reshape(-1, 3))
    smallest = np.where((s.min(axis=0) < 0) & (s.max(axis=0) > 0), 0,
                        np.abs(s).min(axis=0))
    keep = strength > WEAK * smallest
    keep[0] = True
    bloch.hkl_indices, bloch.strength = hkl[keep], strength[keep]
    bloch.g_pool, bloch.g_pool_mag = bloch.g_pool[keep], bloch.g_pool_mag[keep]
    bloch.n_hkl = int(keep.sum())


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
        # the atoms: Z^2, smeared by their vibrations
        g = every @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
        atoms, sum_z = np.zeros(len(g), complex), 0.0
        for j, i in enumerate(cell.basis_atom_index):
            z = basis.occupancy[i] * basis.atomic_number[i]**2
            sum_z += z
            atoms += z * np.exp(-1j * (g @ cell.atom_coordinate[j]) - np.einsum(
                'ij,jk,ik->i', g, cell.u_aniso_m[j], g) / 2)
        self.atoms = (atoms / sum_z).reshape(shape)

    def __call__(self, table, first, second):
        """the matrix for two lists of indices [n, 3]"""
        d = first[:, None] - second[None] + self.most
        return table[d[..., 0], d[..., 1], d[..., 2]]


def channelling(matrix, atoms, norm, m_0, depths):
    """
    Yield for one direction of the beam [n_depths].  With the eigenvectors of
    the structure matrix the integral over the depth is exact.

    matrix : the structure matrix, beam 0 is the incident beam
    atoms : the matrix P
    norm : the intensity of a wave psi, with its weak beams, is psi* norm psi
    m_0 : correction for an inclined surface, for the incident beam
    """
    n = len(matrix)
    start = np.zeros((n, 1), np.complex64)
    start[0] = 1 / m_0
    solved = np.linalg.solve(norm, np.hstack((matrix, start)))
    gamma, c = np.linalg.eig(solved[:, :n])
    a = np.linalg.solve(c, solved[:, n])
    q = (c.conj().T @ ((atoms - norm) @ c)) * np.outer(a.conj(), a)
    change = 1j * (gamma - gamma.conj()[:, None])
    return np.array([1 + (q / (1 - depth * change)).sum().real
                     for depth in depths])


def one_block(xtal, bloch, table, k, depths):
    """
    Yield [n_depths, len(k)] for some wave vectors that are close together.
    Also returns the number of strong beams.

    The weak beams follow the strong ones, psi_w = t psi_s.  They also scatter
    into each other: one by one that is a small effect, but together they make
    the wave at the centre of the atoms.  So t comes from the matrix of all of
    them, for the middle of the block.  Together they can be close to a Bragg
    condition although none of them is alone.  Then t is large, and the beams
    that cause it are included as strong ones.
    """
    s = deviations(bloch, k)
    s[:, 0] = 0
    smallest = np.where((s.min(axis=0) < 0) & (s.max(axis=0) > 0), 0,
                        np.abs(s).min(axis=0))
    strong = bloch.strength > STRONG * smallest
    strong[0] = True
    weak = ~strong & (bloch.strength > WEAK * smallest)
    n = np.count_nonzero(strong)
    beams = np.concatenate((np.flatnonzero(strong), np.flatnonzero(weak)))
    h, s = bloch.hkl_indices[beams], s[:, beams]
    v, atoms = table(table.potential, h, h), table(table.atoms, h, h)
    absorbed = ((v - v.conj().T) / 2j).astype(np.complex64)
    v = ((v + v.conj().T) / 2).astype(np.complex64)
    atoms = atoms.astype(np.complex64)

    while True:
        middle = s[:, n:].mean(axis=0)
        t = -np.linalg.solve(v[n:, n:] + np.diag(middle), v[n:, :n])
        large = np.linalg.norm(t, axis=1) > LARGE
        if not large.any():
            break
        order = np.concatenate((np.arange(n), n + np.flatnonzero(large),
                                n + np.flatnonzero(~large)))
        n += np.count_nonzero(large)
        beams, s = beams[order], s[:, order]
        v, atoms, absorbed = (x[np.ix_(order, order)] for x in (v, atoms, absorbed))
    s, t, middle = (x.astype(y) for x, y in (
        (s, np.float32), (t, np.complex64), (middle, np.float32)))
    both = np.concatenate((np.eye(n, dtype=np.complex64), t))
    back = both.conj().T
    # The absorption and the atoms act on all of them.  (With the strong beams
    # alone the absorption can become negative.)
    potential = v[:n, :n] + v[:n, n:] @ t + 1j * (back @ (absorbed @ both))
    atoms, norm = back @ (atoms @ both), back @ both

    g_n = bloch.g_pool[beams[:n]] @ xtal.norm_dir_m
    result = np.empty((len(depths), len(k)))
    for j in range(len(k)):
        m = (1 / np.sqrt(1 + g_n / (k[j] @ xtal.norm_dir_m))).astype(np.float32)
        # the change of the weak beams from the middle to this pixel
        matrix = potential + (back[:, n:] * (s[j, n:] - middle)) @ t
        matrix[np.arange(n), np.arange(n)] += s[j, :n]
        result[:, j] = channelling(m[:, None] * matrix * m,
                                   m[:, None] * atoms * m, norm, m[0], depths)
    return result, n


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
    choose_pool(xtal, basis, cell, bloch, rc, k)
    return k, Differences(xtal, basis, cell, bloch, rc)


def simulate(here):
    """
    Channelling patterns [n_depths, n_pix, n_pix], 1 = no channelling
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    k, table = prepare(here)
    n_pix = 2 * rc.image_radius
    depths = np.ravel(rc.ecp_depth).astype(float)
    pixels, back = different_pixels(xtal, n_pix)
    size = max(int(n_pix * BLOCK / (2 * rc.ecp_angle)), 1)
    block = pixels // n_pix // size * n_pix + pixels % n_pix // size
    parts = [np.flatnonzero(block == b) for b in np.unique(block)]
    result, beams = np.empty((len(depths), len(pixels))), []

    def run(part):
        result[:, part], n = one_block(xtal, bloch, table, k[pixels[part]], depths)
        beams.append(n)

    workers = max((os.cpu_count() or 2) // 2, 1)
    with sim.threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, parts))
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
