# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 11:26:54 2024

@author: Richard

Simulation control, comparison with experiment, refinement and output.

simulate        LACBED patterns for the current crystal, all thicknesses
figure_of_merit compares them with experiment
refine          one parameter at a time, or all together (least squares)

The order of the refinement and tests of the result are in strategy.py
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.constants import c, h, e, m_e, angstrom
from scipy.ndimage import gaussian_filter, map_coordinates, sobel
from scipy.special import jv
from skimage.filters import median
from skimage.registration import phase_cross_correlation
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patheffects import withStroke
from matplotlib.ticker import PercentFormatter
from pylix_modules import pylix as px
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # it works without, but more slowly
    from contextlib import nullcontext

    def threadpool_limits(*args, **kwargs):
        return nullcontext()

two_colour = LinearSegmentedColormap.from_list(
    "two_color_black_center", [(0.0, "c"), (0.5, "k"), (1.0, "orange")])


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
def propagate(potential, s_g, m, thickness, out):
    """
    Diffracted intensities, for all pixels and all thicknesses at once.

    The wave at the exit surface is exp(iAt) applied to the incident beam,
    where A = m*V*m + s*m^2 is the structure matrix.  Rather than finding the
    eigenvectors of A for each pixel we use a Chebyshev series of the
    exponential.  It only needs products of A with a vector, and since V is
    the same for all pixels these become products of large matrices, which
    computers do very quickly.  The result is the same: the series is
    continued until the remaining terms are negligible.

    potential : complex (n_beams, n_beams), 2 pi^2 U_gh / K
    s_g : (n_pixels, n_beams) deviation parameters
    m : (n_pixels, n_beams) correction for the inclination of the surface
    thickness : (n_thickness,), Angstroms
    out : indices of the output beams; beam 0 is the incident beam
    returns intensities (n_thickness, n_pixels, n_out)
    """
    diagonal = s_g * m**2
    lo, hi = diagonal.min(), diagonal.max()
    centre = (lo + hi) / 2
    # A lies within centre +/- radius
    radius = (hi - lo) / 2 + np.linalg.norm(potential, 2) * (m**2).max()
    x = radius * np.max(thickness)
    n_terms = int(x + 6 * x**(1/3) + 12)
    k = np.arange(n_terms)
    coefficient = ((2 - (k == 0)) * 1j**(k % 4)
                   * jv(k[None], radius * thickness[:, None])
                   * np.exp(1j * centre * thickness[:, None]))
    coefficient = coefficient.astype(np.complex64)
    v_t = (potential.T / radius).astype(np.complex64)
    level = np.abs(m - 1).max() < 1e-7
    # pixels are shared between the processor cores in groups
    workers = max((os.cpu_count() or 2) // 2, 1)
    chunk = min(max(int(np.ceil(len(s_g) / workers)), 32), 384)

    def run(start):
        d = ((diagonal[start:start+chunk] - centre) / radius
             ).astype(np.float32)
        m_ = m[start:start+chunk].astype(np.float32)

        def a_times(psi):
            if level:
                return psi @ v_t + d * psi
            return ((psi * m_) @ v_t) * m_ + d * psi

        phi = np.empty((n_terms, len(d), len(out)), np.complex64)
        # both faces are inclined, the incident wave is divided by m
        psi0 = np.zeros(d.shape, np.complex64)
        psi0[:, 0] = 1 / m_[:, 0]
        psi1 = a_times(psi0)
        phi[0], phi[1] = psi0[:, out], psi1[:, out]
        for j in range(2, n_terms):
            psi0, psi1 = psi1, 2 * a_times(psi1) - psi0
            phi[j] = psi1[:, out]
        psi = np.tensordot(coefficient, phi, 1) * m_[:, out]
        return psi.real**2 + psi.imag**2

    with threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(run, range(0, len(s_g), chunk))),
                              axis=1)


def choose_beams(bloch, rc, number):
    """
    Chooses the strong beams, bloch.strong_beam_indices.

    They are the beams close to the Bragg condition that couple strongly to
    the incident beam or to the output beams.  (Coupling to the incident beam
    alone, |Ug/Sg|, misses beams that matter for weak and forbidden
    reflections: for GeSn [110] it converges to the wrong intensities.)

    The choice is made once and kept during a refinement, otherwise the
    figure of merit would jump.
    """
    s_g = np.abs(bloch.s_g.reshape(-1, bloch.n_hkl))
    closeness = np.mean(1 / np.maximum(s_g, 5e-3), axis=0)
    u = np.abs(bloch.ug_matrix)
    # felix.hkl usually has only some of the equivalent reflections; include
    # all of the same length so that the choice has the symmetry of the crystal
    size, g_z = bloch.g_pool_mag, bloch.g_pool[:, 2]
    similar = np.any((np.abs(size[:, None] - size[bloch.hkl_output]) < 1e-3) &
                     (np.abs(g_z[:, None] - g_z[bloch.hkl_output]) < 1e-3),
                     axis=1)
    score = (u[:, 0] + u[:, similar].mean(axis=1)) * closeness
    score[similar] = np.inf
    n = min(max(number, similar.sum()), bloch.n_hkl)
    limit = np.sort(score)[::-1][n-1]
    rest = np.setdiff1d(np.flatnonzero(score >= limit * (1 - 1e-3)),
                        bloch.hkl_output)
    bloch.strong_beam_indices = np.concatenate((bloch.hkl_output, rest))
    bloch.n_beams = len(bloch.strong_beam_indices)


def beam_symmetries(xtal, grid=True):
    """
    Crystal symmetry operations that change neither the beam direction nor the
    surface normal.  With grid = True only those that turn the grid of pixels
    into itself, so no rotations by 60 or 120 degrees.  Gives a list of
    (rotation in the microscope frame, matrix M) where the indices of Rg are
    hkl @ M.  The first is the identity.
    """
    to_m = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    found = [(np.eye(3), np.eye(3))]
    for matrix in xtal.symmetry_matrix:
        R = to_m @ matrix @ np.linalg.inv(to_m)
        if (not grid or np.abs(R - np.round(R)).max() < 1e-6) \
                and np.abs(R[2] - [0, 0, 1]).max() < 1e-6 \
                and np.abs(R @ xtal.norm_dir_m - xtal.norm_dir_m).max() < 1e-6 \
                and not any(np.allclose(R, other) for other, _ in found):
            found.append((R, np.linalg.inv(matrix)))
    return found


def pattern_symmetry(xtal, bloch, n_pix):
    """
    Symmetry of the patterns, so that only some of the pixels are calculated.

    A crystal symmetry operation R that changes neither the beam direction
    nor the surface normal gives I[Rg](Rk) = I[g](k).  Returns
    pixels : the pixels to calculate, for the others there is an equivalent
    find   : for each pixel, its equivalent in this list
    beams  : for each pixel, the strong beam that takes the place of each
             output beam [n_pixels, n_out]
    """
    beams = bloch.strong_beam_indices
    index = np.arange(n_pix**2)
    best, which = np.copy(index), np.zeros(n_pix**2, dtype=int)
    outputs = [np.arange(bloch.n_out)]
    centred = np.stack(np.meshgrid(*[np.arange(n_pix) - (n_pix - 1) / 2] * 2),
                       axis=-1).reshape(-1, 2)  # k_x, k_y of each pixel
    lookup = {tuple(g): i for i, g in enumerate(bloch.hkl_indices[beams])}
    for R, matrix in beam_symmetries(xtal)[1:]:
        # every beam must have its equivalent in the list
        turned = np.round(bloch.hkl_indices[beams] @ matrix).astype(int)
        new = [lookup.get(tuple(g), -1) for g in turned]
        if min(new) < 0:
            continue
        outputs.append(np.array(new[:bloch.n_out]))
        moved = np.round(centred @ R[:2, :2].T + (n_pix - 1) / 2).astype(int)
        moved = moved[:, 1] * n_pix + moved[:, 0]
        better = moved < best
        best[better], which[better] = moved[better], len(outputs) - 1
    pixels, find = np.unique(best, return_inverse=True)
    return pixels, find, np.array(outputs)[which]


def simulate(xtal, basis, cell, hkl, bloch, cbed, rc):
    """
    Calculates cbed.lacbed_sim [n_thickness, n_pix, n_pix, n_out] for the
    current values in xtal, basis and rc.  Everything is brought up to date
    each time, it takes much less time than the Bloch wave calculation.
    """
    first = rc.iter_count == 0
    start = time.time()

    # electron velocity, wavelength and wave vector
    volts = rc.accelerating_voltage_kv * 1000.0
    bloch.relativistic_correction = 1.0 + e * volts / (m_e * c**2)
    bloch.electron_velocity = \
        c * np.sqrt(1.0 - 1.0 / bloch.relativistic_correction**2)
    wavelength = h / np.sqrt(2.0 * m_e * e * volts *
                             (1.0 + e * volts / (2.0 * m_e * c**2))) / angstrom

    # unit cell and reference frames
    px.reference_frames(xtal, cell, rc)
    xtal.cell_volume = abs(np.linalg.det(xtal.t_mat_c2o))
    px.unique_atom_positions(xtal, basis, cell, rc)
    px.update_coordinates(xtal, cell)

    # mean inner potential, from the scattering factors at g=0
    f_0 = np.array([px.scattering_factor(xtal, basis, rc, np.zeros(1), i)[0]
                    for i in range(basis.n_atoms)])
    f_0 = np.sum(f_0[cell.basis_atom_index] * cell.occupancy)
    # wave vector in the crystal, K^2 = k^2 + 4 pi^2 U_0
    u_0 = bloch.relativistic_correction * f_0 / (np.pi * xtal.cell_volume)
    bloch.big_k_mag = 2 * np.pi * np.sqrt(1 / wavelength**2 + u_0)
    bloch.big_k = np.array([0.0, 0.0, bloch.big_k_mag])

    # beam pool, structure factors, deviation parameters
    px.hkl_make(xtal, hkl, bloch, rc)
    px.Fg_matrix(xtal, basis, cell, bloch, rc)
    n_pix = 2 * rc.image_radius // rc.image_binning
    px.deviation_parameter(bloch, rc, n_pix)
    if bloch.strong_beam_indices is None:
        choose_beams(bloch, rc, rc.min_strong_beams)

    if first:
        rc.n_out = bloch.n_out
        mip = f_0 * h**2 / (2*np.pi * m_e * e * xtal.cell_volume * angstrom**2)
        print(f"  There are {cell.n_atoms} atoms in the unit cell")
        print(f"  Mean inner potential = {mip:.1f} Volts")
        print(f"  Beam pool: {bloch.n_hkl} reflexions ({bloch.n_beams} strong beams)")
        print(f"  Maximum |g| = {np.max(bloch.g_pool_mag)/(2*np.pi):.3f} 1/Å")
        if rc.plot > 0:
            plot_unit_cell(cell)
            plot_beam_pool(bloch)
        if rc.debug > 0:
            for i in range(cell.n_atoms):
                print(f"{cell.atom_label[i]}: {cell.atom_position[i]}")
                print(f"U (microscope frame): {cell.u_aniso_m[i]}")

    # Bloch wave calculation
    beams = bloch.strong_beam_indices
    s_g = bloch.s_g.reshape(-1, bloch.n_hkl)[:, beams]
    k_dot_n = (bloch.tilted_k @ xtal.norm_dir_m).reshape(-1, 1)
    m = 1.0 / np.sqrt(1.0 + bloch.g_dot_norm[beams] / k_dot_n)
    full = 2 * np.pi**2 * bloch.ug_matrix / bloch.big_k_mag
    potential = full[np.ix_(beams, beams)]
    # all other beams in the pool are weak, and included as a perturbation
    # (Bethe potentials), using the mean Sg of the pattern
    weak = np.setdiff1d(np.arange(bloch.n_hkl), beams)
    s_weak = bloch.s_g.reshape(-1, bloch.n_hkl)[:, weak]
    weak = weak[np.abs(s_weak).min(axis=0) > 0.01]
    s_weak = bloch.s_g[..., weak].mean(axis=(0, 1))
    potential = potential - (full[np.ix_(beams, weak)] / s_weak) \
        @ full[np.ix_(weak, beams)]
    # U_0 is already in K, but its absorption is not
    np.fill_diagonal(potential, 1j * np.diag(potential).imag)
    # symmetry: only calculate pixels that are different
    pixels, find, equivalent = pattern_symmetry(xtal, bloch, n_pix)
    needed, column = np.unique(equivalent, return_inverse=True)
    intensity = propagate(potential, s_g[pixels], m[pixels], rc.thickness,
                          needed)
    intensity = intensity[:, find[:, None], column.reshape(equivalent.shape)]
    # in the image x (rc.x_direction) is up and y is to the right
    cbed.lacbed_sim = intensity.reshape(
        len(rc.thickness), n_pix, n_pix, bloch.n_out
        ).transpose(0, 2, 1, 3)[:, ::-1].astype(float)
    if first or rc.write_flag > 0:
        print(f"  Bloch wave calculation done in {time.time()-start:.1f} s, "
              f"{1000*(time.time()-start)/n_pix**2:.2f} ms/pixel")
    rc.iter_count += 1


# ---------------------------------------------------------------------------
# comparison with experiment
# ---------------------------------------------------------------------------
def find_experiment(rc):
    """
    Looks for the folder DM3_{size}x{size} with the experimental patterns.
    Returns a dictionary, indices (h, k, l) : file.
    """
    size = 2 * rc.image_radius
    folder = None
    for path, folders, _ in os.walk(rc.path):
        for name in folders:
            if re.fullmatch(rf"dm3_{size}x{size}", name.lower()):
                folder = folder or os.path.join(path, name)
    if folder is None:
        raise ValueError(f"Experimental images DM3_{size}x{size} not found")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.dm3'))
    materials = {re.split(r"_[+-]\d", f)[0] for f in files}
    if len(materials) > 1:
        raise ValueError(f"{folder} has patterns of different materials: "
                         f"{', '.join(sorted(materials))}")
    found = {}
    for f in files:
        indices = re.findall(r"([+-]\d+)([+-]\d+)([+-]\d+)", f)
        if indices:
            found[tuple(int(x) for x in indices[-1])] = os.path.join(folder, f)
    return found


def load_experiment(bloch, cbed, rc, turn=None, xtal=None):
    """
    Reads the experimental patterns, matching the indices in the file names
    with the simulated patterns.  Returns the number found.

    turn : optional 2x2 matrix, for patterns that were given the wrong
    indices: the pattern of g at beam direction k is used for g' = turn @ g at
    k' = turn @ k, with vectors (x, y) as in the image, x up and y right.
    """
    size = 2 * rc.image_radius
    files = find_experiment(rc)
    cbed.lacbed_expt_raw = np.zeros((size, size, bloch.n_out))
    sources = bloch.hkl_indices[bloch.hkl_output]
    if turn is not None:
        sources = turned_indices(xtal, bloch.g_pool[bloch.hkl_output], turn.T)
        middle = (size - 1) / 2
        row, column = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
        x, y = np.tensordot(turn.T, [middle - row, column - middle], 1)
        pixels = (np.round(middle - x).astype(int),
                  np.round(y + middle).astype(int))
    n_expt = 0
    for i, g in enumerate(sources):
        if tuple(g) in files:
            image = px.read_dm3(files[tuple(g)], size, rc.debug)
            cbed.lacbed_expt_raw[:, :, i] = image if turn is None else image[pixels]
            n_expt += 1
        elif turn is None:
            print(f"{px.hkl_string(g)} not found")
    if n_expt == 0 and turn is None:
        raise ValueError("No matching experimental patterns")
    if turn is None:
        print(f"  {n_expt} experimental patterns loaded")
    return n_expt


def turned_indices(xtal, g, turn):
    """indices of vectors g [n, 3] turned in the plane by a 2x2 matrix"""
    g = np.column_stack((g[:, :2] @ turn.T, g[:, 2]))
    return np.round(g @ np.column_stack(
        (xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m)) / (2 * np.pi)).astype(int)


def noise_level(image, ok):
    """standard deviation of the noise of one pattern, for pixels ok"""
    # this combination of neighbours is zero for a smooth image
    noise = (image[:-2, :-2] + image[2:, :-2] + image[:-2, 2:]
             + image[2:, 2:] - 2 * (image[:-2, 1:-1] + image[2:, 1:-1]
             + image[1:-1, :-2] + image[1:-1, 2:])
             + 4 * image[1:-1, 1:-1])
    return 1.4826 * np.median(np.abs(noise[ok[1:-1, 1:-1]])) / 6


def bin_images(images, n):
    """averages n x n pixels; images [size, size, ...]"""
    if n == 1:
        return np.array(images, dtype=float)
    size = images.shape[0] // n
    return images[:size*n, :size*n].reshape(
        size, n, size, n, *images.shape[2:]).mean(axis=(1, 3))


def prepare_experiment(cbed, rc):
    """
    Bins the experiment and finds the pixels to compare, cbed.valid.

    Pixels that are exactly zero have no data.  A margin is always left out,
    so that the number of pixels compared does not depend on any shift.
    """
    raw = cbed.lacbed_expt_raw
    cbed.lacbed_expt = bin_images(raw, rc.image_binning)
    cbed.valid = bin_images((raw != 0).astype(float), rc.image_binning) > 0.999
    margin = max(int(np.ceil(rc.max_shift / rc.image_binning)), 1)
    cbed.valid[:margin] = cbed.valid[-margin:] = False
    cbed.valid[:, :margin] = cbed.valid[:, -margin:] = False
    if rc.correlation_type == 6:
        mask = bin_images(cbed.lacbed_mask_i[0], rc.image_binning)
        cbed.valid &= mask > mask.max(axis=(0, 1)) / 2
    n_valid = cbed.valid.sum(axis=(0, 1))
    present = n_valid > 0.1 * n_valid.max()
    cbed.valid &= present

    # contribution of each pattern to the figure of merit
    cbed.weight = present.astype(float)
    if rc.weighting_flag == 1:  # the fraction of the variance that is not noise
        for j in np.flatnonzero(present):
            image, ok = cbed.lacbed_expt[:, :, j], cbed.valid[:, :, j]
            sigma = noise_level(image, ok)
            cbed.weight[j] = max(1 - sigma**2 / image[ok].var(), 0.0)
    cbed.weight /= cbed.weight.sum()
    set_distortion_terms(cbed, rc)


def set_distortion_terms(cbed, rc):
    """
    Terms of a smooth distortion that is the same for all patterns.

    cbed.terms [n_terms, n_pix, n_pix] are the polynomials in x and y up to
    third order, made orthogonal, so that the mean square displacement is
    simply the sum of the squares of the coefficients.  In addition there can
    be a displacement proportional to g (cbed.g_xy).

    A change of lattice parameter, voltage or convergence angle looks just
    like a magnification, so when one of these is refined the terms linear
    in x, y and g are left out.
    """
    n = cbed.lacbed_expt.shape[0]
    x = (np.arange(n) + 0.5) * 2 / n - 1
    y, x = np.meshgrid(x, x, indexing='ij')
    scale_refined = np.any(np.isin(rc.refined_variable_type // 10, (3, 4)))
    poly = [x**i * y**(k-i) for k in range(4) for i in range(k+1)]
    q, _ = np.linalg.qr(np.array(poly).reshape(len(poly), -1).T)
    terms = q.T.reshape(-1, n, n) * n
    cbed.terms = np.delete(terms, (1, 2), axis=0) if scale_refined else terms
    cbed.use_g_shift = not scale_refined
    n_coefficients = 2 * len(cbed.terms) + 4 * cbed.use_g_shift
    if cbed.distortion is None or len(cbed.distortion) != n_coefficients:
        cbed.distortion = np.zeros(n_coefficients)


def displacement(cbed, coefficients, j):
    """displacement (rows, columns) of pattern j in unbinned pixels"""
    n = len(cbed.terms)
    u = np.array([np.tensordot(coefficients[:n], cbed.terms, 1),
                  np.tensordot(coefficients[n:2*n], cbed.terms, 1)])
    if cbed.use_g_shift:
        u += (coefficients[2*n:].reshape(2, 2) @ cbed.g_xy[j])[:, None, None]
    return u


def move(image, u):
    """the image at positions displaced by u (rows, columns), in pixels"""
    n_y, n_x = image.shape
    grid = np.array(np.meshgrid(np.arange(n_y), np.arange(n_x), indexing='ij'))
    return map_coordinates(image, grid + u, order=3, mode='nearest')


def distortion_cost(cbed, rc):
    """
    Penalty for distortion.  A root mean square displacement equal to
    rc.distortion_sigma (pixels) adds 1% to the figure of merit.
    """
    return 0.01 * np.sum(cbed.distortion**2) / rc.distortion_sigma**2


def zncc(img1, img2, valid=None):
    """
    Zero-mean normalised cross correlation of two sets of images, both
    [pix_x, pix_y, n], using only valid pixels. Gives n values, from
    -1 = perfect anticorrelation to +1 = perfect correlation.
    Empty images give 0.
    """
    w = np.ones(img1.shape) if valid is None else valid.astype(float)
    n = np.maximum(w.sum(axis=(0, 1)), 1)
    a = (img1 - (img1*w).sum(axis=(0, 1)) / n) * w
    b = (img2 - (img2*w).sum(axis=(0, 1)) / n) * w
    norm = np.sqrt((a**2).sum(axis=(0, 1)) * (b**2).sum(axis=(0, 1)))
    return (a*b).sum(axis=(0, 1)) / np.maximum(norm, 1e-30)


def one_scale(cbed, sim):
    """
    The scale A of the simulation, the same for all patterns, that gives the
    best match with experiment, A*sim + background (one for each pattern).
    """
    top = bottom = 0.0
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        ex, s = cbed.lacbed_expt[:, :, j][ok], sim[:, :, j][ok]
        ex, s = ex - ex.mean(), s - s.mean()
        w = cbed.weight[j] / (ex @ ex)
        top += w * (ex @ s)
        bottom += w * (s @ s)
    return top / (bottom + 1e-30)


def mismatch(cbed, rc, sim):
    """
    Figure of merit of each pattern, 0 = perfect.

    Usually 1 - correlation, which ignores the intensity of each pattern.
    With rc.common_scale it is |difference|^2 / 2|experiment|^2 using one
    scale for all patterns.  That is almost the same number if the relative
    intensities are right, and larger if not.
    """
    if not rc.common_scale:
        return 1 - zncc(cbed.lacbed_expt, sim, cbed.valid)
    scale = one_scale(cbed, sim)
    result = np.ones(sim.shape[2])
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        ex, s = cbed.lacbed_expt[:, :, j][ok], sim[:, :, j][ok]
        ex = ex - ex.mean()
        result[j] = np.sum((ex - scale * (s - s.mean()))**2) / (2 * ex @ ex)
    return result


def dotc(img1, img2, valid):
    """as zncc, but the mean is not subtracted"""
    a, b = img1 * valid, img2 * valid
    norm = np.sqrt((a**2).sum(axis=(0, 1)) * (b**2).sum(axis=(0, 1)))
    return (a*b).sum(axis=(0, 1)) / np.maximum(norm, 1e-30)


def best_shift(expt, sim, valid, limit):
    """
    The shift (rows, columns) of a simulated image, up to +/- limit pixels in
    each direction, that gives the best correlation with experiment.
    """
    e0 = np.where(valid, expt - expt[valid].mean(), 0.0)
    padded = np.pad(sim, limit, mode='edge')
    n_y, n_x = sim.shape
    best = np.empty((2*limit+1, 2*limit+1))
    for i in range(2*limit+1):
        for j in range(2*limit+1):
            s = padded[i:i+n_y, j:j+n_x][valid]
            best[i, j] = (e0[valid] @ s) / (s.std() + 1e-30)
    i, j = np.unravel_index(np.argmax(best), best.shape)
    result = np.array([i, j], dtype=float) - limit
    for axis, (k, line) in enumerate(((i, best[:, j]), (j, best[i]))):
        if 0 < k < 2*limit:  # sub-pixel, from a parabola
            lower, mid, upper = line[k-1:k+2]
            if 2*mid - lower - upper > 0:
                result[axis] += 0.5*(upper-lower) / (2*mid-lower-upper)
    return result


def blur(images, radius):
    """Gaussian blur of a set of images [..., pix_x, pix_y, n]"""
    sigma = (0,) * (images.ndim - 3) + (radius, radius, 0)
    return gaussian_filter(images, sigma=sigma)


def processed_simulation(cbed, rc, t):
    """
    Simulated patterns at thickness index t (or all), blurred.

    Binned experimental pixels are averages, while the simulation is for the
    centre of each pixel, so averaging is included in the blur.
    """
    n = rc.image_binning
    radius = np.hypot(rc.blur_radius if rc.image_processing != 0 else 0.0,
                      np.sqrt((n**2 - 1) / 12)) / n
    sim = cbed.lacbed_sim[t]
    return blur(sim, radius) if radius > 0 else sim


def apply_distortion(cbed, rc, sim, coefficients=None):
    """moves all patterns of a simulation to match the experiment"""
    if coefficients is None:
        coefficients = cbed.distortion
    if not np.any(coefficients):
        return sim
    return np.stack([move(sim[:, :, j], displacement(cbed, coefficients, j)
                          / rc.image_binning)
                     for j in range(sim.shape[2])], axis=2)


def normal_equations(cbed, rc, sim, derivatives):
    """
    Least-squares equations for the parameters and the distortion.

    Each pattern is fitted as a*sim+b.  With e the experiment and s the
    simulation, both with zero mean and unit length, the residual r = e-cc*s
    and the change of the correlation is d(cc) = r.ds.  The equations are
    scaled so that they give the minimum of the mean of 1-cc, the figure of
    merit, also for patterns that don't match well.

    sim : [n_pix, n_pix, n_out], moved with the current distortion
    derivatives : list of dI/dp, each like sim
    returns: matrix, vector for each pattern
    """
    n_p, n_d = len(derivatives), len(cbed.distortion)
    size = n_p + n_d
    matrix = np.zeros((size, size))
    vector = np.zeros((sim.shape[2], size))
    if rc.common_scale:  # also needs the equations for the scale itself
        common = one_scale(cbed, sim)
        with_scale, scale_scale = np.zeros(size), 0.0
        scale_vector = np.zeros(sim.shape[2])
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        ex = cbed.lacbed_expt[:, :, j][ok]
        size_ex = ex.std()
        ex = (ex - ex.mean()) / size_ex
        s = sim[:, :, j][ok]
        s0 = s - s.mean()
        s0 /= np.sqrt(s0 @ s0) + 1e-30
        scale = (ex @ s0) / np.sqrt(np.sum((s - s.mean())**2) + 1e-30)
        columns = [d[:, :, j][ok] for d in derivatives]
        if n_d:
            # simple differences between pixels are too small for sharp lines,
            # so take small steps with the same interpolation as in move()
            d, image = 0.1, sim[:, :, j]
            g_y, g_x = [
                (move(image, step) - move(image, -step))[ok]
                / (2 * d * rc.image_binning)
                for step in (np.array([[[d]], [[0]]]), np.array([[[0]], [[d]]]))]
            terms = cbed.terms[:, ok]
            columns += list(g_y * terms) + list(g_x * terms)
            if cbed.use_g_shift:
                qx, qy = cbed.g_xy[j]
                columns += [g_y*qx, g_y*qy, g_x*qx, g_x*qy]
        if rc.common_scale:
            columns = np.array(columns) * common / size_ex
            columns -= columns.mean(axis=1, keepdims=True)
            fit = common / size_ex * (s - s.mean())
            residual = ex - fit
            w = cbed.weight[j] / len(ex)
            matrix += w * columns @ columns.T
            vector[j] = w * columns @ residual
            with_scale += w * columns @ fit
            scale_scale += w * fit @ fit
            scale_vector[j] = w * fit @ residual
            continue
        columns = np.array(columns) * max(scale, 0.0)
        columns -= columns.mean(axis=1, keepdims=True)
        columns -= np.outer(columns @ s0, s0)
        residual = ex - (ex @ s0) * s0
        cc = (ex @ s0) / np.sqrt(len(ex))
        w = cbed.weight[j] / len(ex) / max(cc, 0.1)
        matrix += w * columns @ columns.T
        vector[j] = w * columns @ residual
    if rc.common_scale:  # the scale follows the other parameters
        matrix -= np.outer(with_scale, with_scale) / scale_scale
        vector -= np.outer(scale_vector, with_scale) / scale_scale
    return matrix, vector


def fit_distortion(cbed, rc, sim, cycles=4):
    """
    Finds the smooth distortion, common to all patterns, that gives the best
    match with the simulation, including the penalty.
    """
    penalty = 0.02 / rc.distortion_sigma**2

    def cost(coefficients):
        moved = apply_distortion(cbed, rc, sim, coefficients)
        return (cbed.weight @ mismatch(cbed, rc, moved)
                + penalty/2 * np.sum(coefficients**2), moved)

    best, moved = cost(cbed.distortion)
    for _ in range(cycles):
        matrix, vector = normal_equations(cbed, rc, moved, [])
        step = np.linalg.solve(
            matrix + penalty * np.eye(len(matrix)),
            vector.sum(axis=0) - penalty * cbed.distortion)
        # a step of more than one pixel is not reliable
        step *= min(1.0, 1.0 / (np.linalg.norm(step) + 1e-30))
        for _ in range(4):
            trial, trial_moved = cost(cbed.distortion + step)
            if trial < best:
                break
            step /= 2
        else:
            break
        gain, best, moved = best - trial, trial, trial_moved
        cbed.distortion = cbed.distortion + step
        if gain < 1e-5:
            break
    return moved


def figure_of_merit(bloch, cbed, rc):
    """
    Compares cbed.lacbed_sim [n_thickness, pix_x, pix_y, n_out] with
    experiment and returns a figure of merit, 0 = perfect, for the best
    thickness (rc.best_t).  It is the mean of 1-correlation for all patterns,
    only using pixels where there are data (cbed.valid).

    correlation_type 2 and 3 shift each pattern independently.  That can make
    a poor simulation look better than it is.  Type 4 uses one smooth
    distortion for the whole set, and adds a penalty for the distortion.
    """
    expt, valid = cbed.lacbed_expt, cbed.valid
    if rc.image_processing == 2 and not rc.blur_fitted:
        radii = np.arange(0.2, 3.1, 0.2)
        fits = [np.min((1 - np.array([zncc(expt, s, valid) for s in
                        blur(cbed.lacbed_sim, r / rc.image_binning)]))
                       @ cbed.weight) for r in radii]
        rc.blur_radius = radii[np.argmin(fits)]
        rc.blur_fitted = True
        print(f"  Best blur={rc.blur_radius:.1f}")

    n_t = len(rc.thickness)
    foms = np.ones((n_t, bloch.n_out))
    sims = []
    for i in range(n_t):
        sim = processed_simulation(cbed, rc, i)
        if rc.correlation_type in (2, 3):
            limit = max(int(rc.max_shift / rc.image_binning), 1)
            moved = np.array(sim)
            for j in np.flatnonzero(cbed.weight):
                shift = best_shift(expt[:, :, j], sim[:, :, j],
                                   valid[:, :, j], limit)
                moved[:, :, j] = move(sim[:, :, j], shift[:, None, None])
                if rc.write_flag > 0:
                    g = px.hkl_string(bloch.hkl_indices[bloch.hkl_output[j]])
                    print(f"Pattern {g} moved by {shift*rc.image_binning}")
            sim = moved
        elif rc.correlation_type == 4:
            sim = apply_distortion(cbed, rc, sim)
        elif rc.correlation_type == 0:
            moved = np.array(sim)
            for j in np.flatnonzero(cbed.weight):
                shift = phase_cross_correlation(
                    expt[:, :, j], sim[:, :, j], upsample_factor=20)[0]
                if np.linalg.norm(shift) * rc.image_binning < rc.max_shift:
                    moved[:, :, j] = move(sim[:, :, j], -shift[:, None, None])
            sim = moved
        sims.append(sim)
        if rc.correlation_type == 3:
            foms[i] = 1 - dotc(expt, sim, valid)
        elif rc.correlation_type == 5:
            foms[i] = 1 - zncc(edges(expt), edges(sim), valid)
        else:
            foms[i] = mismatch(cbed, rc, sim)

    mean = foms @ cbed.weight
    rc.best_t = int(np.argmin(mean))
    fom = mean[rc.best_t]
    if rc.correlation_type == 4:
        # the distortion is found for the best thickness.  The best thickness
        # may then change, so the others are compared again
        for _ in range(3):
            i = rc.best_t
            sims[i] = fit_distortion(cbed, rc, processed_simulation(cbed, rc, i))
            foms[i] = mismatch(cbed, rc, sims[i])
            for k in range(max(i-2, 0), min(i+3, n_t)):
                if k != i:
                    sims[k] = apply_distortion(
                        cbed, rc, processed_simulation(cbed, rc, k))
                    foms[k] = mismatch(cbed, rc, sims[k])
            mean = foms @ cbed.weight
            rc.best_t = int(np.argmin(mean))
            if rc.best_t == i:
                break
        fom = mean[rc.best_t] + distortion_cost(cbed, rc)
    rc.fom_array = foms
    if n_t > 3 and not rc.stages:  # for the report
        rc.thickness_scan = (np.copy(rc.thickness), foms @ cbed.weight)
    rc.lacbed_fit_sigma = foms.std(axis=1)

    if n_t > 1 and (rc.write_flag > 0 or not rc.fit_log):
        present = cbed.weight > 0
        spread = np.std(rc.thickness[np.argmin(foms, axis=0)][present])
        print(f"  Best thickness {0.1*rc.thickness[rc.best_t]:.1f} "
              f"+/- {0.1*spread:.1f} nm")

    # experiment - simulation, each with zero mean and unit variance
    best = sims[rc.best_t]
    cbed.lacbed_fit = best
    cbed.lacbed_diff = np.zeros_like(best)
    scale = one_scale(cbed, best) if rc.common_scale else None
    for j in np.flatnonzero(cbed.weight):
        ok = valid[:, :, j]
        a, b = expt[:, :, j], best[:, :, j]
        size = b[ok].std() + 1e-30 if scale is None else a[ok].std() / scale
        cbed.lacbed_diff[:, :, j] = ok * (
            (a - a[ok].mean()) / a[ok].std() - (b - b[ok].mean()) / size)

    if rc.plot >= 2 and n_t > 1:
        plot_thickness(rc, bloch, cbed)
    return fom


def edges(images):
    """size of the gradient for a set of images [pix_x, pix_y, n]"""
    return np.hypot(sobel(images, axis=0), sobel(images, axis=1))


# ---------------------------------------------------------------------------
# refinement
# ---------------------------------------------------------------------------
def variable_message(vtype):
    """Map variable type -> message string."""
    return variable_format[vtype][0]


# name, number of decimals, unit
variable_format = {
    10: ("Ug amplitude", 3, ""), 11: ("Ug phase", 3, ""),
    20: ("Atom coordinates", 5, ""), 21: ("Occupancy", 3, ""),
    22: ("B_iso", 3, " Å^2"),
    23: ("U[1,1]", 5, " Å^2"), 24: ("U[2,2]", 5, " Å^2"),
    25: ("U[3,3]", 5, " Å^2"), 26: ("U[1,2]", 5, " Å^2"),
    27: ("U[1,3]", 5, " Å^2"), 28: ("U[2,3]", 5, " Å^2"),
    30: ("Lattice parameter a", 4, " Å"), 31: ("Lattice parameter b", 4, " Å"),
    32: ("Lattice parameter c", 4, " Å"), 33: ("Lattice alpha", 4, " rad"),
    34: ("Lattice beta", 4, " rad"), 35: ("Lattice gamma", 4, " rad"),
    40: ("Convergence angle", 4, " Å^-1"), 41: ("Accelerating voltage", 2, " kV"),
    50: ("Kappa", 3, ""), 51: ("Pv", 4, ""),
}


def details(rc, values):
    """
    Text with the values of the variables, but only if there is no report or
    write_flag is on
    """
    if rc.pdf_report and rc.write_flag == 0:
        return ""
    return ", [" + ", ".join(f"{x:.5g}" for x in values) + "]"


def print_current_var(xtal, basis, rc, i):
    """prints a variable, with its uncertainty if there is one"""
    typ, value = rc.refined_variable_type[i], rc.refined_variable[i]
    name, digits, unit = variable_format[typ]
    atom = rc.atom_refine_flag[i]
    text = f"  Atom {atom}, {basis.atom_label[atom]}: " if atom >= 0 else "  "
    text += f"{name} {value:.{digits}f}"
    if rc.refined_variable_sigma is not None \
            and rc.refined_variable_sigma[i] > 0:
        text += f" +/- {rc.refined_variable_sigma[i]:.{digits}f}"
    if typ == 20:
        text += f", position {np.round(basis.atom_position[atom], 5)}"
    print(text + unit)


def variable_check(x, t):
    """
    Keeps variable x of type t within its limits.
    Returns the value, and False if it had to be changed.
    """
    limits = {21: (0.0, 1.0), 22: (0.0, np.inf), 23: (0.0, np.inf),
              24: (0.0, np.inf), 25: (0.0, np.inf), 50: (0.7, 1.3),
              51: (0.0, np.inf)}
    if not np.isfinite(x):
        raise ValueError(f"{variable_message(t)} is not a number")
    low, high = limits.get(t, (-np.inf, np.inf))
    return min(max(x, low), high), low <= x <= high


def within_limits(basis, rc, variables):
    """the nearest allowed values, including the total occupancy of a site"""
    values = np.array([variable_check(x, t)[0] for x, t in
                       zip(variables, rc.refined_variable_type)], dtype=float)
    if 'X' in rc.refine_mode:
        return values
    occupancy = np.flatnonzero(rc.refined_variable_type == 21)
    site = np.array([basis.mult_occ[rc.atom_refine_flag[k]] for k in occupancy])
    for s in set(site):
        k = occupancy[site == s]
        if np.count_nonzero(basis.mult_occ == s) > 1:
            values[k] *= min(1, basis.site_occupancy[s]
                             / max(values[k].sum(), 1e-30))
    return values


def update_variables(xtal, basis, rc):
    """
    Puts the values in rc.refined_variable into xtal, basis and rc.
    See felixrefine.py for the types.  rc.atom_refine_flag gives the index of
    the atom in the basis for each variable (-1 if it's not an atom).

    Atoms that share a site move together, and if one occupancy is refined
    the others change to keep the total the same.
    """
    for i in range(rc.n_variables):
        value = float(rc.refined_variable[i])
        typ = rc.refined_variable_type[i]
        j = rc.atom_refine_flag[i]
        if typ == 20:
            # r' = r - v*(r.v) + v*value.  No wrapping to 0-1, that would
            # change r.v
            v = rc.atom_refine_vec[i]
            step = v * (value - basis.atom_position[j] @ v)
            basis.atom_position[basis.mult_occ == basis.mult_occ[j]] += step
        elif typ == 21:
            # atoms on the same site that are not refined take up the rest
            others = basis.mult_occ == basis.mult_occ[j]
            refined = [k for k in range(rc.n_variables)
                       if rc.refined_variable_type[k] == 21
                       and others[rc.atom_refine_flag[k]]]
            others[[rc.atom_refine_flag[k] for k in refined]] = False
            if np.any(others) and 'X' not in rc.refine_mode:
                total = basis.site_occupancy[j]
                share = basis.site_share[others]
                share = share / share.sum() if share.sum() > 0 \
                    else np.full(len(share), 1 / len(share))
                basis.occupancy[others] = share * max(
                    total - rc.refined_variable[refined].sum(), 0)
            basis.occupancy[j] = value
        elif typ == 22:
            same = basis.mult_occ == basis.mult_occ[j] if rc.same_b else j
            basis.u_aniso[same] = px.isotropic_u(xtal, value / (8 * np.pi**2))
        elif 23 <= typ <= 28:
            a, b = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))[typ - 23]
            # other components may have to follow, see px.allowed_u
            basis.u_aniso[j] += (value - basis.u_aniso[j, a, b]) \
                * rc.atom_refine_vec[i]
        elif 30 <= typ <= 35:
            # the ones that have to be the same change too
            names, same = (("cell_a", "cell_b", "cell_c"), xtal.same_lengths) \
                if typ < 33 else (("cell_alpha", "cell_beta", "cell_gamma"),
                                  xtal.same_angles)
            for k in next(axes for axes in same if (typ - 30) % 3 in axes):
                setattr(xtal, names[k], value)
        elif typ == 40:
            rc.convergence_angle = value
        elif typ == 41:
            rc.accelerating_voltage_kv = value
        elif typ == 50:
            basis.kappa[j] = value
        elif typ == 51:
            basis.pv[j] = value

    j = rc.neutral_atom
    if j is not None:
        number = basis.multiplicity * basis.occupancy  # atoms in the cell
        charge = number * (basis.atomic_number - basis.pc - basis.pv)
        if number[j] > 0:
            basis.pv[j] = max(basis.pv[j] + charge.sum() / number[j], 0.0)


def sim_fom(xtal, basis, cell, hkl, bloch, cbed, rc, variables):
    """simulation and figure of merit for an array of variables"""
    rc.refined_variable = within_limits(basis, rc, variables)
    update_variables(xtal, basis, rc)
    simulate(xtal, basis, cell, hkl, bloch, cbed, rc)
    fom = figure_of_merit(bloch, cbed, rc)
    rc.fit_log.append(fom)
    rc.param_log.append(np.copy(rc.refined_variable))
    print(f"  {rc.iter_count:3d}: figure of merit {100*fom:.3f}%, "
          f"{rc.thickness[rc.best_t]/10:.1f} nm" + details(rc, rc.refined_variable))
    if fom < rc.best_fit:
        rc.best_fit, rc.best_var = fom, np.copy(rc.refined_variable)
        rc.best_distortion = None if cbed.distortion is None \
            else np.copy(cbed.distortion)
    return fom


def refine(xtal, basis, cell, hkl, bloch, cbed, rc):
    """
    One refinement of the variables in rc, ending with a simulation at the
    best point without binning.  See strategy.py for several in sequence.
    """
    here = (xtal, basis, cell, hkl, bloch, cbed, rc)
    scan = np.copy(rc.thickness)
    start_refinement(here)
    run_refinement(here)
    final_simulation(here, scan)


def start_refinement(here):
    """prepares the experiment and clears the record of the refinement"""
    bloch, cbed, rc = here[4:]
    prepare_experiment(cbed, rc)
    g_xy = bloch.g_pool[bloch.hkl_output][:, :2]
    cbed.g_xy = g_xy / np.sqrt(np.mean(np.sum(g_xy**2, axis=1)) + 1e-30)
    rc.fit_log, rc.param_log = [], []
    rc.best_fit = np.inf


def run_refinement(here):
    """refine_method 0: one parameter at a time; 1: all together."""
    methods = {0: refine_one_by_one, 1: refine_together}
    if here[-1].refine_method not in methods:
        raise ValueError("No valid refine method (0,1) in felix.inp")
    methods[here[-1].refine_method](here)


def final_simulation(here, scan):
    """
    Simulation of the refined structure with all pixels, for the refined
    thickness and the values in scan that are close to it.
    """
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    n = rc.iter_count
    binning, rc.image_binning = rc.image_binning, 1
    if rc.refine_method == 1:
        near = scan[np.argsort(np.abs(scan - rc.refined_thickness))[:9]]
        rc.thickness = np.unique(np.append(near, rc.refined_thickness))
        rc.n_thickness = len(rc.thickness)
    prepare_experiment(cbed, rc)
    if rc.best_distortion is not None:
        cbed.distortion = rc.best_distortion
    print("Final simulation, all pixels")
    fom = sim_fom(*here, rc.best_var)
    if binning > 1:  # not quite comparable with the others
        rc.fit_log.pop()
        rc.param_log.pop()
    if rc.refine_method == 1 and abs(rc.thickness[rc.best_t]
                                     - rc.refined_thickness) > 25:
        print(f"  ***Thickness {rc.thickness[rc.best_t]/10:.1f} nm is a better "
              "match: start again from there, or with other values***")
    rc.best_fit = fom
    print(f"Refinement complete after {n} simulations, "
          f"figure of merit {100*fom:.3f}%")
    if rc.correlation_type == 4:
        print(f"  Residual distortion {np.linalg.norm(cbed.distortion):.2f} "
              f"pixels (rms), {100*distortion_cost(cbed, rc):.3f}% of the "
              "figure of merit")
    for i in range(rc.n_variables):
        print_current_var(xtal, basis, rc, i)


def refine_one_by_one(here):
    """
    Finds the minimum for each variable in turn with parabolas.  The first
    step is halved in each cycle, which ends when the improvement is less
    than rc.precision, or if rc.precision < 0 when the scale is less than
    |rc.precision|.
    """
    rc = here[-1]
    print("One parameter at a time")
    sim_fom(*here, rc.refined_variable)
    # refinement_scale > 0 is the first step, except for coordinates;
    # refinement_scale < 0 uses the default steps in pylix_dicts
    step = np.array(rc.refined_variable_scale, dtype=float)
    if rc.refinement_scale > 0:
        step[:] = rc.refinement_scale
        step[rc.refined_variable_type == 20] *= 0.1
    scale = abs(rc.refinement_scale)
    while True:
        before = rc.best_fit
        for i in range(rc.n_variables):
            print(f"Changing {variable_message(rc.refined_variable_type[i])}")
            minimise_variable(here, i, step[i])
        gain = before - rc.best_fit
        step, scale = step / 2, scale / 2
        print(f"Improvement {100*gain:.3f}%")
        if rc.plot > 0:
            plot_progress(rc)
        if rc.precision > 0 and gain < rc.precision:
            break
        if rc.precision <= 0 and scale < max(abs(rc.precision), 1e-6):
            break


def minimise_variable(here, i, step, max_steps=10):
    """one-dimensional minimum of variable i, from the best point so far"""
    rc = here[-1]
    base = np.copy(rc.best_var)
    typ = rc.refined_variable_type[i]
    points = {base[i]: rc.best_fit}

    def measure(x):
        x, _ = variable_check(x, typ)
        if min(abs(x - p) for p in points) < 1e-3 * step:
            return False
        trial = np.copy(base)
        trial[i] = x
        points[x] = sim_fom(*here, trial)
        return True

    if not measure(base[i] + step):  # at a limit
        step = -step
        measure(base[i] + step)
    for _ in range(max_steps):
        x = np.array(sorted(points))
        y = np.array([points[p] for p in x])
        k = int(np.argmin(y))
        if len(x) > 2 and 0 < k < len(x) - 1:  # we have a minimum
            curve = np.polyfit(x[k-1:k+2] - x[k], y[k-1:k+2] - y[k], 2)
            new = x[k] - curve[1] / (2 * curve[0])
            predicted = curve[1]**2 / (4 * curve[0])
            # change of the variable that would make the fit worse by 0.01%;
            # see refine_together for a proper uncertainty
            rc.refined_variable_sigma[i] = np.sqrt(1e-4 / curve[0])
            if predicted < 0.1 * abs(rc.precision) or not measure(new):
                break
        elif k == 0:
            if not measure(x[0] - 1.6 * (x[1] - x[0])):
                break
        elif not measure(x[-1] + 1.6 * (x[-1] - x[-2])):
            break


THICKNESS_STEP = 5.0  # Angstroms, for the derivative


def simulate_at(here, variables, t):
    """processed simulations at one point, for t and one step on each side"""
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    rc.thickness = t + THICKNESS_STEP * np.array([-1., 0., 1.])
    rc.n_thickness = 3
    rc.refined_variable = np.array(variables)
    update_variables(xtal, basis, rc)
    simulate(*here)
    return processed_simulation(cbed, rc, slice(None))


def find_derivatives(here, values, t, start):
    """
    dI/dp for all variables, one simulation for each.  start is the simulation
    for values and thickness t, with the same beams.  The last one, for the
    thickness, is left empty.
    """
    basis, rc = here[1], here[6]
    raw = np.zeros((len(values) + 1, *start.shape))
    for i in range(len(values)):
        # small steps, a line moves by a pixel if the angle changes by 1%
        d = rc.refined_variable_scale[i] * \
            (0.002 if rc.refined_variable_type[i] == 40 else 0.02)
        trial = np.copy(values)
        trial[i] += d
        if np.any(within_limits(basis, rc, trial) != trial):
            d = -d  # away from a limit
            trial[i] = values[i] + d
        raw[i] = (simulate_at(here, trial, t)[1] - start) / d
    return raw


def correct_derivatives(rc, raw, step, change):
    """
    Broyden's method: changes the derivatives as little as possible to agree
    with the change of the simulation that a step gave.
    """
    scale = np.append(rc.refined_variable_scale, THICKNESS_STEP)
    step = step[:len(scale)]
    size = step / scale
    raw += np.multiply.outer(size / scale / (size @ size + 1e-30),
                             change - np.tensordot(step, raw, 1))


def misfit(cbed, rc, sim, shape):
    """
    Figure of merit including the penalty for a distortion with coefficients
    shape, the simulation after the distortion, and the figure of merit of
    each pattern
    """
    moved = apply_distortion(cbed, rc, sim, shape)
    foms = mismatch(cbed, rc, moved)
    return cbed.weight @ foms + 0.01 * np.sum(shape**2) \
        / rc.distortion_sigma**2, moved, foms


def equations(cbed, rc, moved, raw, shape):
    """
    normal_equations for the variables, thickness and distortion, with the
    penalty.  raw are the derivatives before they are moved.
    Returns the matrix, the vector and the vector of each pattern.
    """
    n_p = len(raw)
    derivatives = [apply_distortion(cbed, rc, d, shape) for d in raw]
    matrix, vector = normal_equations(cbed, rc, moved, derivatives)
    prior = np.zeros(len(matrix))
    prior[n_p:] = 0.02 / rc.distortion_sigma**2
    matrix += np.diag(prior)
    total = vector.sum(axis=0)
    total[n_p:] -= prior[n_p:] * shape
    return matrix, total, vector


def limited_step(basis, rc, start, matrix, total, damping, held=()):
    """
    Least-squares step from the values in start.  A variable at its limit that
    wants to go further is fixed and the others are calculated again without
    it.  Variables in the list held do not change.
    Returns the new values, and the whole step (variables, thickness, shape).
    """
    n_v, typ = len(start), rc.refined_variable_type
    n_p = n_v + 1
    scale = np.sqrt(np.diag(matrix)) + 1e-30
    free = np.ones(len(scale), dtype=bool)
    free[list(held)] = False
    while True:
        step = np.zeros(len(scale))
        step[free] = np.linalg.solve(
            (matrix / np.outer(scale, scale)
             + damping * np.eye(len(scale)))[np.ix_(free, free)],
            (total / scale)[free]) / scale[free]
        stuck = [i for i in np.flatnonzero(free[:n_v])
                 if step[i] != 0 and start[i] ==
                 variable_check(start[i] + step[i], typ[i])[0]]
        if not stuck:
            break
        free[stuck] = False
    # not more than one pixel and 50 Angstroms at a time
    step[n_p:] *= min(1, 1 / (np.linalg.norm(step[n_p:]) + 1e-30))
    step[n_v] = np.clip(step[n_v], -50, 50)
    trial = within_limits(basis, rc, start + step[:n_v])
    step[:n_v] = trial - start
    return trial, step


def refine_together(here, max_cycles=30):
    """
    Refines all variables, the thickness and the distortion together by least
    squares (Levenberg-Marquardt) on the difference between simulation and
    experiment, see normal_equations.

    The derivatives of the patterns, dI/dp, need one simulation for each
    variable.  This is only done at the start, when there is no more progress
    and at the end.  In between they are corrected using the difference
    between the last two simulations (Broyden's method).

    Too few beams give small errors in the patterns that look like a change of
    composition, but they hardly matter for the derivatives.  So when
    rc.accurate_beams is more than rc.min_strong_beams it is used for the
    simulations that are compared with experiment, and the smaller number for
    the derivatives.  The larger number is used for both in the last cycles,
    otherwise the variables stop about one standard deviation from the minimum.

    Uncertainties are found from the scatter between patterns: each pattern
    is one independent measurement, not each pixel, since the errors of
    neighbouring pixels are related.
    """
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    print("All parameters together")
    if rc.correlation_type not in (1, 4, 6):
        print("  Using one distortion for all patterns (correlation type 4)")
        rc.correlation_type = 4
    if rc.correlation_type != 4:
        cbed.distortion = np.zeros(0)
    n_v = rc.n_variables
    fom = sim_fom(*here, rc.refined_variable)

    two_sets = rc.accurate_beams > rc.min_strong_beams
    few = bloch.strong_beam_indices
    if two_sets:
        choose_beams(bloch, rc, rc.accurate_beams)
        print(f"  {len(few)} beams for derivatives and {bloch.n_beams} for "
              "comparison with experiment")
    many = bloch.strong_beam_indices

    def evaluate(variables, t, beams=many):
        bloch.strong_beam_indices = beams
        return simulate_at(here, variables, t)

    best = np.copy(rc.refined_variable)
    t = float(rc.thickness[rc.best_t])
    shape = np.copy(cbed.distortion)
    sims = evaluate(best, t)
    fom, moved, foms = misfit(cbed, rc, sims[1], shape)
    damping, converged, d_t = 1e-3, False, THICKNESS_STEP
    raw = None  # derivatives, before they are moved
    for cycle in range(max_cycles):
        fresh = raw is None
        if fresh:
            fom_fresh, best_fresh = fom, np.copy(best)
            damping = min(damping, 1e-3)
            start = evaluate(best, t, few)[1] if two_sets else sims[1]
            bloch.strong_beam_indices = few
            raw = find_derivatives(here, best, t, start)
        raw[n_v] = (sims[2] - sims[0]) / (2*d_t)
        latest = raw
        n_p = n_v + 1
        matrix, total, vector = equations(cbed, rc, moved, raw, shape)
        # uncertainty from the scatter between patterns
        spread = vector - vector.mean(axis=0)
        inverse = np.linalg.pinv(matrix, hermitian=True)
        n_g = np.count_nonzero(cbed.weight)
        rc.covariance = covariance = inverse @ (spread.T @ spread) @ inverse \
            * n_g / max(n_g - 1, 1)
        sigma = np.sqrt(np.diag(covariance))
        accepted = False
        for _ in range(6):
            trial, step = limited_step(basis, rc, best, matrix, total, damping)
            t_new = max(t + step[n_v], 2*d_t)
            shape_new = shape + step[n_p:]
            # Nothing more to gain.  The figure of merit is not enough: when
            # variables are correlated (occupancies of a shared site) it
            # hardly changes, although they are still far from the best values
            # (a step can also be small because of the damping)
            small = damping < 0.02 and np.all(
                np.abs(step[:n_v]) < 0.2 * sigma[:n_v])
            if small and step @ total - step @ matrix @ step / 2 \
                    < 0.02 * abs(rc.precision):
                break
            sims_new = evaluate(trial, t_new)
            result = misfit(cbed, rc, sims_new[1], shape_new)
            if result[0] <= fom:
                accepted = True
                break
            if result[0] - fom < 1e-7:
                break
            damping = max(damping * 10, 1e-3)
            if not fresh:  # better derivatives rather than a smaller step
                break
        # no need to calculate them again if nothing has changed since then
        fresh = fresh or (fom_fresh - fom < 0.1 * abs(rc.precision) and np.all(
            np.abs(best - best_fresh) < sigma[:n_v]))
        if not accepted and not fresh:
            raw = None
            continue
        if not accepted:
            converged = True
        else:
            gain = fom - result[0]
            correct_derivatives(rc, raw, step, sims_new[1] - sims[1])
            best, t, shape, sims = trial, t_new, shape_new, sims_new
            fom, moved, foms = result
            damping = max(damping / 10, 1e-6)
            # finished when the improvement is small and the variables change
            # by less than their uncertainty
            converged = gain < 0.2 * abs(rc.precision) and small
            if converged and not fresh:  # make sure
                converged, raw = False, None
        rc.fit_log.append(fom)
        rc.param_log.append(np.copy(best))
        print(f"  {rc.iter_count:3d}: figure of merit {100*fom:.3f}%, "
              f"{t/10:.2f} nm" + details(rc, best))
        if converged and two_sets:  # finish with the accurate derivatives
            two_sets, few, raw = False, many, None
        elif converged:
            break
    else:
        print("  ***Not converged, please start again from these values***")
    rc.refined_variable_sigma = sigma[:n_v]
    rc.refined_thickness = t
    print(f"  Thickness {t/10:.2f} +/- {sigma[n_v]/10:.2f} nm")
    norm = np.outer(sigma, sigma) + 1e-30
    rc.correlation = (covariance / norm)[:n_v, :n_v]
    if n_v > 1 and (rc.write_flag > 0 or not rc.pdf_report):
        print("  Correlations between the variables:")
        print(np.round(rc.correlation, 2))
    bloch.strong_beam_indices = many
    specific_changes(cbed, basis, rc, latest, shape, matrix)
    rc.best_var, rc.best_fit, rc.pattern_fom = best, fom, foms
    rc.thickness_sigma = sigma[n_v]
    cbed.derivatives = latest
    rc.best_distortion = shape if len(shape) else None
    rc.refined_variable = np.copy(best)
    update_variables(xtal, basis, rc)
    if rc.plot > 0:
        plot_progress(rc)


def quick_refit(here, held=(), fresh=False, cycles=8):
    """
    Finds the best values again after something in the model or the data has
    changed a little, starting from the refined ones and using their
    derivatives.  This takes a few simulations instead of a whole refinement.

    held  : variables (indices) that keep the value they have in rc.best_var
    fresh : calculate the derivatives again, needed if the blur is different
    Returns values, thickness, figure of merit, that of each pattern
    """
    basis, cbed, rc = here[1], here[5], here[6]
    best, t = np.copy(rc.best_var), rc.refined_thickness
    shape = np.zeros(0) if rc.best_distortion is None else rc.best_distortion
    n_v = rc.n_variables
    cbed.distortion = shape
    sims = simulate_at(here, best, t)
    fom, moved, foms = misfit(cbed, rc, sims[1], shape)
    raw = find_derivatives(here, best, t, sims[1]) if fresh \
        else np.copy(cbed.derivatives)
    damping, failed = 1e-3, 0
    for _ in range(cycles):
        raw[n_v] = (sims[2] - sims[0]) / (2 * THICKNESS_STEP)
        matrix, total, _ = equations(cbed, rc, moved, raw, shape)
        trial, step = limited_step(basis, rc, best, matrix, total, damping,
                                   held)
        t_new = max(t + step[n_v], 2 * THICKNESS_STEP)
        new = simulate_at(here, trial, t_new)
        result = misfit(cbed, rc, new[1], shape + step[n_v+1:])
        small = np.all(np.abs(step[:n_v]) < 0.1 * rc.refined_variable_sigma)
        # a step in the wrong direction is also used for the derivatives
        correct_derivatives(rc, raw, step, new[1] - sims[1])
        if result[0] < fom:
            best, t, shape, sims = trial, t_new, shape + step[n_v+1:], new
            fom, moved, foms = result
            damping, failed = max(damping / 10, 1e-6), 0
        else:
            damping, failed = max(damping * 30, 1e-2), failed + 1
        if small or failed == 3:
            break
    return best, t, fom, foms


def specific_changes(cbed, basis, rc, derivatives, shape, matrix):
    """
    The part of the change of the patterns, dI/dp, that is specific to each
    variable: what is left when everything that can be imitated by the other
    variables, thickness and distortion has been taken away.

    Least squares uses exactly this image as the mask (with + and -) to find
    each variable: step = sum(specific * difference) / sum(specific**2).  The
    size of the specific part, compared with the whole change, shows if a
    variable can be found independently of the others.  Images are in
    cbed.lacbed_sig, rc.specific has the fractions.
    """
    n_v, n_p = rc.n_variables, len(derivatives)
    inverse = np.linalg.pinv(matrix, hermitian=True)
    size = np.diag(inverse)[:n_v] * np.diag(matrix)[:n_v]
    rc.specific = 1 / np.sqrt(np.maximum(size, 1.0))
    moved = np.stack([apply_distortion(cbed, rc, d, shape)
                      for d in derivatives])
    # only the variables and thickness are subtracted from the images
    inverse = np.linalg.pinv(matrix[:n_p, :n_p], hermitian=True)
    cbed.lacbed_sig = np.tensordot(
        inverse[:n_v] / np.diag(inverse)[:n_v, None], moved, 1)
    if rc.pdf_report and rc.write_flag == 0:
        return
    print("  Part of the change that is specific to each variable:")
    for i in range(n_v):
        warning = "  ***hard to separate from the others***" \
            if rc.specific[i] < 0.25 else ""
        print(f"    {variable_label(basis, rc, i)}: "
              f"{100*rc.specific[i]:.0f}%{warning}")


# ---------------------------------------------------------------------------
# tests of beam numbers and of correlations between variables
# ---------------------------------------------------------------------------
def optimise_pool(xtal, basis, cell, hkl, bloch, cbed, rc):
    """
    Simulations with decreasing numbers of strong beams, compared with the
    largest number, to help choose min_strong_beams for a refinement.
    """
    strong = np.array([300, 250, 200, 170, 140, 120, 100, 80, 60, 40])
    rc.min_reflection_pool = max(rc.min_reflection_pool, 400)
    results = []
    for n in strong:
        rc.min_strong_beams = n
        bloch.strong_beam_indices = None
        t0 = time.time()
        simulate(xtal, basis, cell, hkl, bloch, cbed, rc)
        t0 = time.time() - t0
        if n == strong[0]:
            baseline = cbed.lacbed_sim
            print_LACBED(bloch, cbed, rc, 0)
        change = 1 - np.array([zncc(a, b) for a, b in
                               zip(baseline, cbed.lacbed_sim)])
        biggest = np.abs(baseline - cbed.lacbed_sim).max()
        results.append((bloch.n_beams, t0, change.mean(), change.max(), biggest))
        print(f"  {bloch.n_beams:4d} beams, {t0:6.1f} s: 1-correlation "
              f"{100*change.mean():.3f}% (mean), {100*change.max():.3f}% "
              f"(worst pattern), largest change of intensity {biggest:.5f}")
    results = np.array(results)
    if rc.plot > 0:
        for k, label in ((2, '1 - correlation'), (1, 'Time (s)')):
            fig, ax = plt.subplots(figsize=(10, 10))
            if k == 2:
                ax.semilogy(results[1:, 0], results[1:, 2], 'o-', label='mean')
                ax.semilogy(results[1:, 0], results[1:, 3], 'o-', label='worst')
                ax.legend(fontsize=22)
            else:
                ax.plot(results[:, 0], results[:, 1], 'o-')
            finish_plot(ax, 'Strong beams', label)
    return results


def correlations(xtal, basis, cell, hkl, bloch, cbed, rc):
    """
    Changes each variable and gives the correlation of the changes in each
    LACBED pattern.  Takes the baseline simulation as a reference.
    """
    nv = rc.n_variables
    reference = np.copy(cbed.lacbed_sim[0])
    start = np.copy(rc.refined_variable)
    cbed.lacbed_sig = np.zeros((nv, *reference.shape))
    for i in range(nv):
        t = rc.refined_variable_type[i]
        delta = rc.refined_variable_scale[i]
        if not variable_check(start[i] + delta, t)[1]:
            delta = -delta  # try going the other way
            if not variable_check(start[i] + delta, t)[1]:
                raise ValueError(" ## Variable out of range ##")
        print(f"{i}:  Changing {variable_message(t)} by {delta}")
        rc.refined_variable = np.copy(start)
        rc.refined_variable[i] += delta
        update_variables(xtal, basis, rc)
        print_current_var(xtal, basis, rc, i)
        simulate(xtal, basis, cell, hkl, bloch, cbed, rc)
        cbed.lacbed_sig[i] = (cbed.lacbed_sim[0] - reference) / delta
        for j in range(rc.n_out):
            remove_outliers(cbed.lacbed_sig[i, :, :, j])
        # single signature output to show we're making progress
        if rc.plot > 0:
            print_sig_pattern(i, 0, cbed, basis, rc)
    rc.refined_variable = start
    update_variables(xtal, basis, rc)
    cbed.lacbed_sim = reference[None]

    # Fisher matrix approach.  We normalise each difference image to
    # be a unit vector and we take these to be S = dI/dp
    # To improve refinement of variable i we want to find regions
    # that have high values of dI/dp for variable i and low values
    # for other variables.  So for variable i vs j we want a mask where
    # we emphasise large positive values of di_dj = abs(S[i])-abs(S[j]).
    S = cbed.lacbed_sig / np.sqrt(np.sum(cbed.lacbed_sig**2, axis=(1, 2),
                                         keepdims=True))
    pairs = [(i, j) for i in range(nv) for j in range(i+1, nv)]
    # correlation between parameters i and j is rho = (dI/dp)[i] . (dI/dp)[j]
    cbed.correlation_matrix = np.array(
        [np.sum(S[i] * S[j], axis=(0, 1)) for i, j in pairs])
    di_dj = np.array([np.abs(S[i]) - np.abs(S[j]) for i, j in pairs])
    cbed.lacbed_mask_i = np.maximum(di_dj, 0)
    cbed.lacbed_mask_j = np.maximum(-di_dj, 0)
    # we can load these masks to weight subsequent refinement
    save_masks(cbed, bloch, rc)


def remove_outliers(img):
    """
    replaces pixels that differ from a median filtered image by more than
    100 times the median difference
    """
    m = median(img)
    diff = np.abs(img - m)
    mask = diff > 100 * np.median(diff)
    img[mask] = m[mask]


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def save_masks(cbed, bloch, rc):
    """Saves weighting masks, mask_i (0_) and mask_j (1_)"""
    folder = os.path.join(rc.path, rc.output_folder, 'Masks')
    os.makedirs(folder, exist_ok=True)
    for i, g in enumerate(bloch.hkl_indices[bloch.hkl_output]):
        for j in range(len(cbed.lacbed_mask_i)):
            for k, mask in enumerate((cbed.lacbed_mask_i, cbed.lacbed_mask_j)):
                mask[j, :, :, i].astype(np.float64).tofile(
                    os.path.join(folder, f"{k}_{j}_{px.hkl_string(g)}.bin"))


def output_names(xtal, rc):
    """name of the material for files, and the folder for the results"""
    name = re.sub(r'[<>:"/\\|?*]', '_', xtal.chemical_formula)
    return name, os.path.join(rc.path, rc.output_folder, name)


def save_LACBED(xtal, bloch, cbed, rc):
    """
    Saves LACBED patterns as .bin (float64) and .png, in a folder for the
    material with one for each thickness.  After a refinement it is only the
    best thickness, otherwise all of them.
    """
    name, main = output_names(xtal, rc)
    refined = rc.fit_log is not None
    for j in ([rc.best_t] if refined else range(len(rc.thickness))):
        # 0.1 nm steps are kept if there are any
        t = f"{rc.thickness[j]/10:.1f}".removesuffix(".0")
        folder = os.path.join(main, f"{t}nm")
        os.makedirs(folder, exist_ok=True)
        for i, g in enumerate(bloch.hkl_indices[bloch.hkl_output]):
            image = np.ascontiguousarray(cbed.lacbed_sim[j, :, :, i])
            fname = os.path.join(folder, f"{name}_{px.hkl_string(g)}_{t}nm")
            image.tofile(fname + ".bin")
            plt.imsave(fname + ".png", image, cmap='gray')
    print(f"Patterns saved in {main}")


def save_structure(xtal, basis, rc):
    """the refined structure as a .cif, next to the patterns"""
    name, folder = output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    px.write_cif(os.path.join(folder, f"{name}_refined.cif"), xtal, basis, rc)


def finish_plot(ax, x_label, y_label, percent=False):
    """common layout for graphs"""
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.tick_params(labelsize=22)
    ax.set_xlabel(x_label, size=24)
    ax.set_ylabel(y_label, size=24)
    plt.show()


def show_image(ax, img, cmap):
    """images with negative values are cyan/orange, zero is black"""
    if img.min() < 0 < img.max():
        ax.imshow(img, cmap=two_colour, norm=TwoSlopeNorm(
            vmin=img.min(), vcenter=0.0, vmax=img.max()))
    else:
        ax.imshow(img, cmap=cmap)
    ax.axis('off')


def print_montage(bloch, images, cmap, title=""):
    """images [pix_x, pix_y, n], labelled with their indices"""
    n = images.shape[2]
    n_cols = int(np.ceil(np.sqrt(n)))
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(n_cols*3, n_rows*3))
    text_effect = [withStroke(linewidth=3, foreground='black')]
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i < n:
            show_image(ax, images[:, :, i], cmap)
            g = bloch.hkl_indices[bloch.hkl_output[i]]
            ax.annotate("".join(map(str, g)), xy=(5, 5), color='w', size=20,
                        xycoords='axes pixels', path_effects=text_effect)
    if title:
        axes[0, 0].annotate(title, xy=(0.03, 0.88), xycoords='axes fraction',
                            size=20, color='c', path_effects=text_effect)
    plt.tight_layout()
    plt.show()


def print_LACBED(bloch, cbed, rc, image_type):
    """
    Plots all LACBED patterns in a montage
    image_type options 0=sim, 1=expt, 2=difference (expt - sim), 3=signature
    """
    if rc.plot < 1:
        return
    if image_type == 0:  # all thicknesses for the first simulation
        chosen = range(len(rc.thickness)) if rc.iter_count == 1 \
            and rc.plot > 1 else [rc.best_t]
        for j in chosen:
            print_montage(bloch, cbed.lacbed_sim[j], 'pink',
                          f"{rc.thickness[j]/10:.0f} nm")
    elif image_type == 1:
        print_montage(bloch, cbed.lacbed_expt_raw, 'gray')
    elif image_type == 2:
        print_montage(bloch, cbed.lacbed_diff, 'gray', "Expt - sim")
    else:
        for j in range(rc.n_variables):
            print_montage(bloch, cbed.lacbed_sig[j], 'gray',
                          variable_message(rc.refined_variable_type[j]))


def variable_label(basis, rc, i):
    """name of variable i for graphs and text"""
    atom = rc.atom_refine_flag[i]
    label = variable_message(rc.refined_variable_type[i])
    return f"{basis.atom_label[atom]}: {label}" if atom >= 0 else label


def print_sig_pattern(i, j, cbed, basis, rc):
    """signature (dI/dp) of variable i, pattern j"""
    fig, ax = plt.subplots(1, 1)
    show_image(ax, cbed.lacbed_sig[i, :, :, j], 'gray')
    ax.annotate(variable_label(basis, rc, i), xy=(5, 5), color='w', size=14,
                xycoords='axes pixels',
                path_effects=[withStroke(linewidth=3, foreground='black')])
    plt.show()


def plot_unit_cell(cell):
    """drawing of the unit cell seen along the beam"""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(cell.atom_coordinate[:, 0], cell.atom_coordinate[:, 1], s=100,
               color=plt.cm.prism(cell.atomic_number / 103), linewidth=1,
               edgecolor=plt.cm.plasma(cell.atom_position[:, 2] % 1))
    ax.set_aspect('equal')
    ax.grid(True)
    plt.show()


def plot_beam_pool(bloch):
    """the beam pool, coloured by Laue zone; strong beams are larger"""
    g = bloch.g_pool / (2*np.pi)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor('black')
    size = np.full(len(g), 8)
    size[bloch.strong_beam_indices] = 40
    ax.scatter(g[:, 0], g[:, 1], s=size, c=g[:, 2], cmap='brg',
               norm=mcolors.Normalize(g[:, 2].min(), g[:, 2].max() + 1e-6))
    ax.annotate("Beam pool", xy=(5, 5), color='white',
                xycoords='axes pixels', size=24)
    ax.set_aspect('equal')
    ax.grid(True, color='grey', linestyle='--', linewidth=0.5)
    ax.set_xlabel('1/Å')
    plt.show()


def plot_thickness(rc, bloch, cbed):
    """figure of merit against thickness for all patterns"""
    fig, ax = plt.subplots(figsize=(15, 10))
    t = rc.thickness / 10
    ax.plot(t, rc.fom_array @ cbed.weight, 'ro')
    colours = plt.cm.gnuplot(np.linspace(0, 1, bloch.n_out))
    styles = ['-', '-.', '--', ':']
    for i in np.flatnonzero(cbed.weight):
        g = bloch.hkl_indices[bloch.hkl_output[i]]
        ax.plot(t, rc.fom_array[:, i], color=colours[i],
                linestyle=styles[i % 4], label="".join(map(str, g)))
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    finish_plot(ax, 'Thickness (nm)', 'Figure of merit', percent=True)


def plot_progress(rc):
    """figure of merit after each cycle"""
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.plot(rc.fit_log)
    finish_plot(ax, 'Iteration', 'Figure of merit', percent=True)


def plot_parameter(rc, i):
    """figure of merit against variable i"""
    fig, ax = plt.subplots(figsize=(10, 10))
    x = np.array(rc.param_log)[:, i]
    order = np.argsort(x)
    ax.plot(x[order], np.array(rc.fit_log)[order], 'o-', markersize=10)
    ax.grid(True)
    finish_plot(ax, variable_message(rc.refined_variable_type[i]),
                'Figure of merit', percent=True)


def plot_charge_density(xtal, basis, rc, i):
    # plots radial charge density of atom i in the basis
    """radial electron density of the core and valence shells"""
    r = np.linspace(1e-6, xtal.r_max, xtal.n_points)
    fig, ax = plt.subplots(1, 1)
    w_f = 10
    fig.set_size_inches(w_f, w_f)
    # charge densities
    cd_core = basis.core[i, :] * r**2
    cd_valence = basis.valence[i, :] * r**2
    cd_total = cd_core + cd_valence
    plt.plot(r, cd_core, label='core')
    plt.plot(r, cd_valence, label='valence')
    plt.plot(r, cd_total, label='total')
    ax.set_xlim(left=1e-02)
    ax.set_ylim(bottom=1e-02)
    ax.set_xlabel(r'$r$, Å', size=24)
    ax.set_ylabel(r'Charge density, electrons/Å$^3$', size=24)
    ax.legend(loc='best', fontsize=22)
    plt.yscale('log')
    plt.xscale('log')
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    if rc.scatter_factor_method == 4:
        tit = f"Radial charge density for {basis.atom_label[i]} (Coppens)"
    else:
        tit = f"Radial charge density for {basis.atom_label[i]} (Bunge)"
    plt.title(tit, fontsize=24)
    annotation = f"Kappa = {basis.kappa[i]:.2f}"
    plt.annotate(annotation, xy=(0.17, 0.5), xycoords='figure fraction',
                 size=22)
    # annotation = f"Pv = {basis.pv[i]:.2f}"
    # plt.annotate(annotation, xy=(0.17, 0.45), xycoords='figure fraction',
    #              size=22)
    plt.show()


def plot_f_e(basis, rc, s, f_kappa, f_k, i):
    # plot the scattering factor only when it's being refined
    """electron scattering factors"""
    fig, ax = plt.subplots(1, 1)
    w_f = 10
    fig.set_size_inches(w_f, w_f)
    smax = 300
    plt.plot(s[1:smax], f_kappa[1:smax], label='$f_e$')
    # plt.plot(s[:smax], f_x[:smax], label='$f_X$')
    plt.plot(s[1:smax], f_k[1:smax], linestyle='-.', label='$f_e(0)$')
    # plt.plot(s[:smax], f_xx[:smax], linestyle='-.', label='$f_X(e)$')
    # plt.yscale('log')
    ax.set_ylim(bottom=0)
    # ax.set_xlim(left=0)
    # ax.set_ylim(top=10)
    ax.set_xlabel(r'$s$ (Å$^{-1}$)', size=24)
    ax.set_ylabel(r'$f_e$', size=24)
    ax.legend(loc='best', fontsize=22)
    # plt.xscale('log')
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.grid(True, which='both')
    tit = f"Electron scattering factor for atom {basis.atom_label[i]}"
    plt.title(tit, fontsize=24)
    annotation = f"Kappa = {basis.kappa[i]:.2f}"
    plt.annotate(annotation, xy=(0.15, 0.2), xycoords='figure fraction',
                 size=22)
    annotation = f"Pv = {basis.pv[i]:.2f}"
    plt.annotate(annotation, xy=(0.15, 0.15), xycoords='figure fraction',
                 size=22)
    plt.show()
    return


def plot_f_x(s, f_x_v, f_x_c, kappa, pv, name):
    """
    Utility subroutine to plot x-ray scattering factors
    """
    fig, ax = plt.subplots(1, 1)
    w_f = 10
    fig.set_size_inches(w_f, w_f)
    plt.plot(s, f_x_v, label='valence')
    if f_x_c is not None:
        plt.plot(s, f_x_c, linestyle='-.', label='core')
        plt.plot(s, f_x_v+f_x_c, linestyle=':', label='total')
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.grid(True, which='both')
    tit = f"X-ray scattering factor for atom {name}"
    plt.title(tit, fontsize=24)
    ax.set_xlabel(r'$s$ (Å$^{-1}$)', size=24)
    ax.set_ylabel('$f_x$', size=24)
    ax.set_xlim(left=0)
    ax.legend(loc='best', fontsize=22)
    # plt.xscale('log')
    annotation = f"Kappa = {kappa:.2f}"
    plt.annotate(annotation, xy=(0.6, 0.8), xycoords='figure fraction',
                 size=22)
    annotation = f"Pv = {pv:.2f}"
    plt.annotate(annotation, xy=(0.6, 0.75), xycoords='figure fraction',
                 size=22)
    plt.show()


def plot_correlation(rc, bloch, basis, cbed):
    """
    Plots correlations between variables as a heatmap table
    column = correlation
    row = reflection
    """
    # cbed.correlation_matrix has shape [n_correlations, n_images]
    i, j = np.triu_indices(rc.n_variables, k=1)
    corr = abs(cbed.correlation_matrix).T
    n_corr = cbed.correlation_matrix.shape[0]

    label = [variable_label(basis, rc, k) for k in range(rc.n_variables)]

    # labels for correlations
    col_labels = [f"{label[a]}\n{label[b]}" for a, b in zip(i, j)]

    # labels for reflections
    row_labels = [
        f"{bloch.hkl_indices[bloch.hkl_output[i],0]}"
        f"{bloch.hkl_indices[bloch.hkl_output[i],1]}"
        f"{bloch.hkl_indices[bloch.hkl_output[i],2]}"
        for i in range(rc.n_out)]

    # sort
    if rc.n_variables == 2:
        order = np.argsort(corr[:, 0])
        corr = corr[order]
        row_labels = [row_labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(rc.n_variables+2, 0.2*rc.n_out+4))
    text_effect = withStroke(linewidth=1, foreground='black')
    # colour by |correlation|, green=0, red=1
    # im =
    ax.imshow(np.abs(corr), vmin=0, vmax=1, cmap='RdYlGn_r', aspect='auto')

    # ticks
    ax.set_xticks(np.arange(n_corr))
    ax.set_xticklabels(col_labels, rotation=90)
    ax.set_yticks(np.arange(rc.n_out))
    ax.set_yticklabels(row_labels)

    # values in cells
    for i in range(n_corr):
        for j in range(rc.n_out):
            ax.text(i, j, f"{100*corr[j,i]:.0f}%", ha='center', va='center',
                    color='w', path_effects=[text_effect], fontsize=14)
    # cbar = plt.colorbar(im, ax=ax)
    tit = "Correlations"
    plt.title(tit, fontsize=24)
    
    plt.tight_layout()
    plt.show()
