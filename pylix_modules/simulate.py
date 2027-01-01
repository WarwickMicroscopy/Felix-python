# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 11:26:54 2024

@author: Richard

Simulation control, comparison with experiment, refinement and output.

simulate        LACBED patterns for the current crystal, all thicknesses
figure_of_merit compares them with experiment
refine_together all variables by least squares

The order of the refinement and tests of the result are in strategy.py
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.constants import c, h, e, m_e, angstrom
from scipy.linalg import null_space
from scipy.ndimage import binary_dilation, convolve1d, map_coordinates
from scipy.optimize import minimize_scalar
from scipy.special import ive, jv
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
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
SLICE = 300.0  # Angstroms, or less with strong absorption


def propagate(potential, s_g, m, thickness, out, workers=None):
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
    workers : number of threads, 1 if this is already one of several
    returns intensities (n_thickness, n_pixels, n_out)
    """
    thickness = np.asarray(thickness, dtype=float)
    diagonal = s_g * m**2
    lo, hi = diagonal.min(), diagonal.max()
    # the mean absorption goes into the centre as well (this would be wrong for
    # a tilted specimen, where V is multiplied by m)
    level = np.abs(m - 1).max() < 1e-7
    centre = (lo + hi) / 2 + 1j * np.diag(potential).imag.mean() * level
    # A lies within centre +/- radius
    middle = potential - 1j * centre.imag * np.eye(len(potential))
    radius = (hi - lo) / 2 + np.linalg.norm(middle, 2) * (m**2).max()
    v_t = (middle.T / radius).astype(np.complex64)

    def series(t):
        """coefficients of the Chebyshev series [n_terms, len(t)]"""
        x = radius * np.max(t)
        k = np.arange(int(x + 6 * x**(1/3) + 12))
        return ((2 - (k == 0)) * 1j**(k % 4) * jv(k[None], radius * t[:, None])
                * np.exp(1j * centre * t[:, None])).astype(np.complex64)

    # With absorption the terms get larger with thickness and nearly cancel,
    # and with single precision the small differences between simulations are
    # lost, or for heavy atoms and large thicknesses the numbers overflow.  So
    # the crystal is divided into slices, thin enough that the terms only
    # increase by exp(2).
    growth = np.linalg.norm(middle - middle.conj().T, 2) / 2 * (m**2).max()
    slice_ = min(SLICE, 2 / max(growth, 1e-9))
    number = np.maximum(np.ceil(thickness / slice_ - 1e-9), 1).astype(int) - 1
    steps = []  # which thicknesses end in each slice, and the coefficients
    for n in range(number.max() + 1):
        ends = np.flatnonzero(number == n)
        inside = thickness[ends] - n * slice_
        if n < number.max():  # and the wave at the end of the slice
            inside = np.append(inside, slice_)
        steps.append((ends, series(inside)))
    # pixels are shared between the processor cores in groups
    workers = workers or max((os.cpu_count() or 2) // 2, 1)
    chunk = min(max(int(np.ceil(len(s_g) / workers)), 32), 384)

    def run(start):
        d = ((diagonal[start:start+chunk] - centre.real) / radius
             ).astype(np.float32)
        m_ = m[start:start+chunk].astype(np.float32)

        def a_times(psi):
            if level:
                return psi @ v_t + d * psi
            return ((psi * m_) @ v_t) * m_ + d * psi

        def terms(psi):
            """T_k(A) psi"""
            yield psi
            new = a_times(psi)
            while True:
                yield new
                psi, new = new, 2 * a_times(new) - psi

        # both faces are inclined, the incident wave is divided by m
        psi = np.zeros(d.shape, np.complex64)
        psi[:, 0] = 1 / m_[:, 0]
        result = np.empty((len(thickness), len(d), len(out)), np.float32)
        for n, (ends, c) in enumerate(steps):
            phi = np.empty((c.shape[1] if len(ends) else 0, len(d), len(out)),
                           np.complex64)
            onward = 0
            for k, term in zip(range(c.shape[1]), terms(psi)):
                if len(ends):
                    phi[k] = term[:, out]
                if n < len(steps) - 1:
                    onward = onward + c[-1, k] * term
            if len(ends):
                wave = np.tensordot(c[:len(ends)], phi, 1) * m_[:, out]
                result[ends] = wave.real**2 + wave.imag**2
            psi = onward
        return result

    starts = range(0, len(s_g), chunk)
    if workers == 1:
        return np.concatenate([run(start) for start in starts], axis=1)
    with threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(run, starts)), axis=1)


TILES = 8  # the pattern is divided into 8 x 8 parts, each with its own beams


def tile_numbers(n_pix):
    """
    The part of the pattern that each pixel belongs to [n_pix**2].  The parts
    are the same after a mirror, so equivalent pixels have equivalent beams.
    """
    k = np.arange(n_pix) * TILES // n_pix
    k = np.minimum(k, k[::-1])
    k = np.where(np.arange(n_pix) < n_pix / 2, k, TILES - 1 - k)
    return (k[:, None] * TILES + k).ravel()


def choose_beams(bloch, rc, number):
    """
    Chooses the strong beams for each part of the pattern, a list
    bloch.strong_beam_indices.

    They are the beams close to the Bragg condition that couple strongly to
    the incident beam or to the output beams.  (Coupling to the incident beam
    alone, |Ug/Sg|, misses beams that matter for weak and forbidden
    reflections: for GeSn [110] it converges to the wrong intensities.)

    A D-LACBED pattern covers such a range of angles that a beam can be close
    to the Bragg condition on one side and far from it on the other.  With one
    list for the whole pattern several times more beams are needed for the
    same accuracy.  The list of each part starts with bloch.common_beams: the
    output beams and their equivalents.

    The choice is made once and kept during a refinement, otherwise the
    figure of merit would jump.
    """
    s_g = np.abs(bloch.s_g.reshape(-1, bloch.n_hkl))
    tiles = tile_numbers(bloch.s_g.shape[0])
    u = np.abs(bloch.ug_matrix)
    # felix.hkl usually has only some of the equivalent reflections; include
    # all of the same length so that the choice has the symmetry of the crystal
    size, g_z = bloch.g_pool_mag, bloch.g_pool[:, 2]
    similar = np.any((np.abs(size[:, None] - size[bloch.hkl_output]) < 1e-3) &
                     (np.abs(g_z[:, None] - g_z[bloch.hkl_output]) < 1e-3),
                     axis=1)
    bloch.common_beams = np.concatenate((bloch.hkl_output, np.setdiff1d(
        np.flatnonzero(similar), bloch.hkl_output)))
    coupling = u[:, 0] + u[:, similar].mean(axis=1)
    n = min(max(number, similar.sum()), bloch.n_hkl)
    bloch.strong_beam_indices = []
    for tile in range(TILES**2):
        s_tile = s_g[tiles == tile]
        if len(s_tile) == 0:  # fewer pixels than parts
            bloch.strong_beam_indices.append(bloch.common_beams)
            continue
        score = coupling * np.mean(1 / np.maximum(s_tile, 5e-3), axis=0)
        score[similar] = np.inf
        limit = np.sort(score)[::-1][n-1]
        rest = np.setdiff1d(np.flatnonzero(score >= limit * (1 - 1e-3)),
                            bloch.common_beams)
        bloch.strong_beam_indices.append(
            np.concatenate((bloch.common_beams, rest)))
    bloch.n_beams = max(map(len, bloch.strong_beam_indices))


def pixel_positions(n_pix):
    """up and right of each pixel of a pattern, -1 to 1 between the edges"""
    k = (np.arange(n_pix) + 0.5) * 2 / n_pix - 1
    return np.array(np.meshgrid(-k, k, indexing='ij'))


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


def pattern_symmetry(xtal, bloch, n_pix, wanted=None, symmetric=True):
    """
    Symmetry of the patterns, so that only some of the pixels are calculated.

    A crystal symmetry operation R that changes neither the beam direction
    nor the surface normal gives I[Rg](Rk) = I[g](k).  wanted : the pixels
    that are needed (default all).  symmetric = False: calculate all of them,
    if the specimen does not have the symmetry of the crystal.  Returns
    pixels : the pixels to calculate, for the others there is an equivalent
    find   : for each wanted pixel, its equivalent in this list
    beams  : for each wanted pixel, the one of bloch.common_beams that takes
             the place of each output beam [n_pixels, n_out]
    """
    beams = bloch.common_beams
    index = np.arange(n_pix**2)
    best, which = np.copy(index), np.zeros(n_pix**2, dtype=int)
    outputs = [np.arange(bloch.n_out)]
    centred = np.stack(np.meshgrid(*[np.arange(n_pix) - (n_pix - 1) / 2] * 2),
                       axis=-1).reshape(-1, 2)  # k_x, k_y of each pixel
    lookup = {tuple(g): i for i, g in enumerate(bloch.hkl_indices[beams])}
    for R, matrix in beam_symmetries(xtal)[1:] if symmetric else []:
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
    if wanted is None:
        wanted = index
    pixels, find = np.unique(best[wanted], return_inverse=True)
    return pixels, find, np.array(outputs)[which[wanted]]


def set_thickness(rc):
    """the list of thicknesses to try, from the settings"""
    if rc.final_thickness > rc.initial_thickness + rc.delta_thickness:
        rc.thickness = np.arange(rc.initial_thickness, rc.final_thickness,
                                 rc.delta_thickness, dtype=float)
    else:
        rc.thickness = np.array([rc.initial_thickness], dtype=float)
    rc.n_thickness = len(rc.thickness)


def prepare_crystal(xtal, basis, cell, bloch, rc):
    """
    Everything that does not depend on the pattern, for the current values in
    xtal, basis and rc: the wave vector, reference frames and atoms of the unit
    cell.  Returns the sum of the scattering factors at g = 0.
    """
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
    return f_0


def prepare_beams(here):
    """the pool, structure factors and strong beams, without a simulation"""
    xtal, basis, cell, hkl, bloch, _, rc = here
    prepare_crystal(xtal, basis, cell, bloch, rc)
    px.hkl_make(xtal, hkl, bloch, rc)
    px.Fg_matrix(xtal, basis, cell, bloch, rc)
    px.deviation_parameter(bloch, rc, 2 * rc.image_radius // rc.image_binning)
    if bloch.strong_beam_indices is None:
        choose_beams(bloch, rc, rc.min_strong_beams)


def effective_potential(bloch, full, beams, s_tile):
    """
    The potential between the strong beams of one part of the pattern.  All
    other beams in the pool are weak, and included as a perturbation (Bethe
    potentials), using the mean Sg of this part.
    """
    others = np.ones(bloch.n_hkl, dtype=bool)
    others[beams] = False
    others &= np.abs(s_tile).min(axis=0) > 0.01
    weak = np.flatnonzero(others)
    potential = full[np.ix_(beams, beams)] - (
        full[np.ix_(beams, weak)] / s_tile[:, weak].mean(axis=0)) \
        @ full[np.ix_(weak, beams)]
    # U_0 is already in K, but its absorption is not
    np.fill_diagonal(potential, 1j * np.diag(potential).imag)
    return potential


def intensities_at(here, k_xy, thickness):
    """
    Intensities at any beam directions k_xy [n, 2] (1/Angstrom, with 2 pi; x is
    up and y to the right in the images), each with the beams that simulate()
    uses in that part of the pattern.  Returns [n, n_out].
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    edge = 2 * np.pi * rc.convergence_angle
    k = np.column_stack((k_xy, np.sqrt(
        bloch.big_k_mag**2 - np.sum(k_xy**2, axis=1))))
    s_all = -(k @ bloch.g_pool.T + bloch.g_pool_mag**2 / 2) / bloch.big_k_mag
    s_all[:, 0] = 0.0
    s_g, tiles = bloch.s_g.reshape(-1, bloch.n_hkl), tile_numbers(len(bloch.s_g))
    full = 2 * np.pi**2 * bloch.ug_matrix / bloch.big_k_mag
    n_pix = len(bloch.s_g)
    pixel = np.clip(((k_xy / edge + 1) / 2 * n_pix).astype(int), 0, n_pix - 1)
    part = tiles[pixel[:, 1] * n_pix + pixel[:, 0]]
    result = np.empty((len(k), bloch.n_out))

    def calculate(tile):
        mine, beams = part == tile, bloch.strong_beam_indices[tile]
        m = 1.0 / np.sqrt(1.0 + bloch.g_dot_norm[beams]
                          / (k[mine] @ xtal.norm_dir_m)[:, None])
        potential = effective_potential(bloch, full, beams, s_g[tiles == tile])
        result[mine] = propagate(potential, s_all[mine][:, beams], m,
                                 [thickness], np.arange(bloch.n_out), workers=1)[0]

    workers = max((os.cpu_count() or 2) // 2, 1)
    with threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        list(pool.map(calculate, np.unique(part)))
    return result


def simulate(xtal, basis, cell, hkl, bloch, cbed, rc):
    """
    Calculates cbed.lacbed_sim [n_thickness, n_pix, n_pix, n_out] for the
    current values in xtal, basis and rc.  Everything is brought up to date
    each time, it takes much less time than the Bloch wave calculation.
    """
    first = rc.iter_count == 0
    start = time.time()
    f_0 = prepare_crystal(xtal, basis, cell, bloch, rc)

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
        print(f"  Beam pool: {bloch.n_hkl} reflexions ({bloch.n_beams} strong beams "
              "in each part of the pattern)")
        print(f"  Maximum |g| = {np.max(bloch.g_pool_mag)/(2*np.pi):.3f} 1/Å")
        if rc.plot > 0:
            plot_unit_cell(cell)
            plot_beam_pool(bloch)
        if rc.debug > 0:
            for i in range(cell.n_atoms):
                print(f"{cell.atom_label[i]}: {cell.atom_position[i]}")
                print(f"U (microscope frame): {cell.u_aniso_m[i]}")

    # Bloch wave calculation
    s_g = bloch.s_g.reshape(-1, bloch.n_hkl)
    k_dot_n = (bloch.tilted_k @ xtal.norm_dir_m).reshape(-1, 1)
    full = 2 * np.pi**2 * bloch.ug_matrix / bloch.big_k_mag
    # only calculate pixels that are compared with experiment (in the image x
    # (rc.x_direction) is up and y is to the right) and different by symmetry
    wanted = np.arange(n_pix**2)
    if cbed.needed is not None and len(cbed.needed) == n_pix:
        wanted = np.flatnonzero(cbed.needed[::-1].T)
    wedge = np.any(rc.thickness_gradient)
    pixels, find, equivalent = pattern_symmetry(xtal, bloch, n_pix, wanted,
                                                not wedge)
    extra = np.tensordot(rc.thickness_gradient, pixel_positions(n_pix), 1
                         )[::-1].T.ravel()  # thickness, in a wedge
    needed, column = np.unique(equivalent, return_inverse=True)
    intensity = np.empty((len(rc.thickness), len(pixels), len(needed)),
                         np.float32)
    tiles = tile_numbers(n_pix)

    def calculate(tile):
        """one part of the pattern, with its own beams"""
        mine = np.flatnonzero(tiles[pixels] == tile)
        beams = bloch.strong_beam_indices[tile]
        m = 1.0 / np.sqrt(1.0 + bloch.g_dot_norm[beams] / k_dot_n[pixels[mine]])
        potential = effective_potential(bloch, full, beams, s_g[tiles == tile])
        s = s_g[pixels[mine]][:, beams]
        if not wedge:
            intensity[:, mine] = propagate(potential, s, m, rc.thickness,
                                           needed, workers=1)
            return
        # each pixel has its own thickness: cubic interpolation between four
        # values that cover the small range in this part
        own = extra[pixels[mine]]
        low, high = own.min() - 0.01, own.max() + 0.01
        node = np.linspace(low, high, 4)
        several = propagate(potential, s, m, np.add.outer(
            node, rc.thickness).ravel(), needed, workers=1)
        intensity[:, mine] = sum(
            np.prod([(own - b) / (a - b) for b in node if b != a], axis=0
                    )[:, None] * part for a, part in
            zip(node, several.reshape(4, len(rc.thickness), *several.shape[1:])))

    workers = max((os.cpu_count() or 2) // 2, 1)
    with threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
        list(pool.map(calculate, np.unique(tiles[pixels])))
    images = np.zeros((len(rc.thickness), n_pix**2, bloch.n_out))
    images[:, wanted] = intensity[:, find[:, None],
                                  column.reshape(equivalent.shape)]
    cbed.lacbed_sim = images.reshape(
        len(rc.thickness), n_pix, n_pix, bloch.n_out
        ).transpose(0, 2, 1, 3)[:, ::-1]
    if first or rc.write_flag > 0:
        print(f"  Bloch wave calculation done in {time.time()-start:.1f} s, "
              f"{1000*(time.time()-start)/len(pixels):.2f} ms/pixel")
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
    for path, folders, _ in os.walk(os.path.join(rc.path, rc.data_folder)):
        for name in folders:
            if re.fullmatch(rf"dm3_{size}x{size}", name.lower()):
                folder = folder or os.path.join(path, name)
    if folder is None:
        raise ValueError(f"{rc.set_name}Experimental images DM3_{size}x{size} "
                         "not found")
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
    set_background(cbed, rc)

    # The simulation is only needed where some pattern has data, and around it
    # for the blur, the distortion and the cubic interpolation.  (When the
    # crystal is bent or tilted a large part can be empty.)
    largest = max(rc.blur_radius, 3.0 if rc.image_processing == 2 else 0.0)
    around = 6 + int(np.ceil(4 * largest + rc.max_shift
                             / rc.image_binning))
    cbed.needed = binary_dilation(cbed.valid.any(axis=2), iterations=around,
                                  structure=np.ones((3, 3), dtype=bool))
    set_distortion_terms(cbed, rc)


def set_background(cbed, rc):
    """
    Smooth background that is left free in each pattern: a polynomial in x and
    y of order rc.background_order, fitted together with the scale of the
    simulation.  0 is a constant.  cbed.background[j] has the terms for the
    valid pixels of pattern j, orthonormal, [n_valid, n_terms].
    """
    cbed.background = [None] * cbed.valid.shape[2]
    if rc.background_order < 1:
        return
    x = np.linspace(-1, 1, cbed.valid.shape[0])
    y, x = np.meshgrid(x, x, indexing='ij')
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        terms = [x[ok]**i * y[ok]**(k-i) for k in range(rc.background_order + 1)
                 for i in range(k + 1)]
        cbed.background[j] = np.linalg.qr(np.array(terms).T)[0]


def without_background(cbed, values, j):
    """
    The part of values [..., n_valid] of pattern j that a smooth background
    can't describe.  Comparing these parts of experiment and simulation is the
    same as fitting the background again for every comparison.
    """
    terms = cbed.background[j]
    if terms is None:
        return values - values.mean(axis=-1, keepdims=True)
    return values - (values @ terms) @ terms.T


def set_distortion_terms(cbed, rc):
    """
    Terms of a smooth distortion that is the same for all patterns.

    cbed.terms [n_terms, n_pix, n_pix] are the polynomials in x and y up to
    third order, made orthogonal, so that the mean square displacement is
    simply the sum of the squares of the coefficients.  In addition there can
    be a displacement proportional to g (cbed.g_xy).

    A change of convergence angle or voltage looks just like a magnification,
    the same along x and y, so when one of these is refined the magnification
    is left out.  Rotation, unequal stretch and the displacement proportional
    to g stay.  Lattice parameters can imitate most terms linear in x, y and
    g, and when they are refined all of these are left out.

    cbed.allowed [all terms, n_coefficients] has the combinations that are
    left, orthonormal, or None = all of them.
    """
    n = cbed.lacbed_expt.shape[0]
    x = (np.arange(n) + 0.5) * 2 / n - 1
    y, x = np.meshgrid(x, x, indexing='ij')
    lattice_refined = np.any(np.isin(rc.refined_variable_type,
                                     (30, 31, 32, 33, 34, 35)))
    scale_refined = np.any(np.isin(rc.refined_variable_type, (40, 41)))
    poly = [x**i * y**(k-i) for k in range(4) for i in range(k+1)]
    q, _ = np.linalg.qr(np.array(poly).reshape(len(poly), -1).T)
    terms = q.T.reshape(-1, n, n) * n
    cbed.terms = np.delete(terms, (1, 2), axis=0) if lattice_refined else terms
    cbed.use_g_shift = not lattice_refined
    n_coefficients = 2 * len(cbed.terms) + 4 * cbed.use_g_shift
    cbed.allowed = None
    if scale_refined and not lattice_refined:
        # the displacement (y, x), written as coefficients of the terms
        magnification = np.zeros(n_coefficients)
        magnification[:2*len(terms)] = np.ravel(
            [np.tensordot(terms, v, 2) for v in (y, x)])
        cbed.allowed = null_space(magnification[None])
        n_coefficients -= 1
    if cbed.distortion is None or len(cbed.distortion) != n_coefficients:
        cbed.distortion = np.zeros(n_coefficients)


def displacement(cbed, coefficients, j):
    """displacement (rows, columns) of pattern j in unbinned pixels"""
    if cbed.allowed is not None:
        coefficients = cbed.allowed @ coefficients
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
        ex, s = (without_background(cbed, v, j) for v in (ex, s))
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
    if not rc.common_scale and rc.background_order < 1:
        return 1 - zncc(cbed.lacbed_expt, sim, cbed.valid)
    scale = one_scale(cbed, sim) if rc.common_scale else None
    result = np.ones(sim.shape[2])
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        ex, s = cbed.lacbed_expt[:, :, j][ok], sim[:, :, j][ok]
        ex, s = (without_background(cbed, v, j) for v in (ex, s))
        if scale is None:
            result[j] -= ex @ s / (np.sqrt((ex @ ex) * (s @ s)) + 1e-30)
        else:
            result[j] = np.sum((ex - scale * s)**2) / (2 * ex @ ex)
    return result


def blur(images, radius):
    """
    Gaussian blur of a set of images [..., pix_x, pix_y, n].

    The discrete form of a Gaussian, exp(-t) I_n(t) with t = radius**2.  Values
    of a normal Gaussian at each pixel are wrong when it is narrower than a
    pixel, as it often is after binning.  This has the right width for any
    radius, and its derivative is exactly blur_derivative.
    """
    n = int(np.ceil(5 * radius)) + 3
    kernel = ive(np.arange(-n, n + 1), radius**2)
    for axis in (-3, -2):
        images = convolve1d(images, kernel / kernel.sum(), axis=axis)
    return images


def total_blur(rc):
    """radius in binned pixels, with the average over a binned pixel"""
    n = rc.image_binning
    return np.hypot(rc.blur_radius if rc.image_processing != 0 else 0.0,
                    np.sqrt((n**2 - 1) / 12)) / n


def blur_derivative(rc, images):
    """
    dI/d(blur_radius) from images that are already blurred.  A Gaussian obeys
    the diffusion equation, dI/d(radius**2) = 1/2 (d2I/dx2 + d2I/dy2), so this
    needs no simulation.
    """
    second = sum(convolve1d(images, [1.0, -2.0, 1.0], axis=axis)
                 for axis in (-3, -2))
    return rc.blur_radius / rc.image_binning**2 * second


SMALLEST_BLUR = 0.1  # pixels.  The derivative is zero for no blur at all


def fit_blur(cbed, rc):
    """
    The best rc.blur_radius for a simulation, to start a refinement.  Only
    needs the best thickness, which is checked again with the new blur.
    """
    def fom(radius, i):
        rc.blur_radius = float(radius)
        sim = processed_simulation(cbed, rc, i)
        if rc.correlation_type == 4:
            sim = apply_distortion(cbed, rc, sim)
        return cbed.weight @ mismatch(cbed, rc, sim)

    last, n_t = None, len(rc.thickness)
    for _ in range(3):
        i = int(np.argmin([fom(rc.blur_radius, k) for k in range(n_t)])) \
            if n_t > 1 else 0
        if i == last:
            break
        rc.blur_radius = max(float(minimize_scalar(
            fom, args=(i,), bounds=(0, LARGEST_BLUR), method="bounded",
            options={"xatol": 0.02}).x), SMALLEST_BLUR)
        last = i
    print(f"  Best blur {rc.blur_radius:.2f} pixels")
    if rc.refined_variable is not None:  # start from there
        rc.refined_variable[rc.refined_variable_type == 44] = rc.blur_radius


LARGEST_BLUR = 8.0  # pixels


def processed_simulation(cbed, rc, t):
    """
    Simulated patterns at thickness index t (or all), blurred.

    Binned experimental pixels are averages, while the simulation is for the
    centre of each pixel, so averaging is included in the blur.
    """
    radius = total_blur(rc)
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


def normal_equations(cbed, rc, sim, derivatives, tiles=None):
    """
    Least-squares equations for the parameters and the distortion.

    Each pattern is fitted as a*sim+b, where b is a constant or a smooth
    background.  With e the experiment and s the
    simulation, both with zero mean and unit length, the residual r = e-cc*s
    and the change of the correlation is d(cc) = r.ds.  The equations are
    scaled so that they give the minimum of the mean of 1-cc, the figure of
    merit, also for patterns that don't match well.

    sim : [n_pix, n_pix, n_out], moved with the current distortion
    derivatives : list of dI/dp, each like sim
    tiles : optional [n_pix, n_pix], numbers of the parts of a pattern that
    count as separate measurements
    returns: matrix, vector for each pattern (or each part of one)
    """
    n_p, n_d = len(derivatives), len(cbed.distortion)
    size = n_p + n_d
    tiles = np.zeros(sim.shape[:2], dtype=int) if tiles is None else tiles
    n_t = tiles.max() + 1
    matrix = np.zeros((size, size))
    vector = np.zeros((sim.shape[2], n_t, size))

    def parts(columns, residual, ok):
        """columns @ residual for each part of a pattern"""
        order = np.argsort(tiles[ok], kind='stable')
        ends = np.searchsorted(tiles[ok][order], np.arange(n_t + 1))
        return np.array([columns[:, k] @ residual[k] for k in
                         (order[a:b] for a, b in zip(ends[:-1], ends[1:]))])

    if rc.common_scale:  # also needs the equations for the scale itself
        common = one_scale(cbed, sim)
        with_scale, scale_scale = np.zeros(size), 0.0
        scale_vector = np.zeros((sim.shape[2], n_t))
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        ex = cbed.lacbed_expt[:, :, j][ok]
        ex = without_background(cbed, ex, j)
        size_ex = ex.std()
        ex = ex / size_ex
        s = without_background(cbed, sim[:, :, j][ok], j)
        s0 = s / (np.sqrt(s @ s) + 1e-30)
        scale = (ex @ s0) / np.sqrt(s @ s + 1e-30)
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
            shape = list(g_y * terms) + list(g_x * terms)
            if cbed.use_g_shift:
                qx, qy = cbed.g_xy[j]
                shape += [g_y*qx, g_y*qy, g_x*qx, g_x*qy]
            if cbed.allowed is not None:
                shape = cbed.allowed.T @ np.array(shape)
            columns += list(shape)
        if rc.common_scale:
            columns = without_background(
                cbed, np.array(columns) * common / size_ex, j)
            fit = common / size_ex * s
            residual = ex - fit
            w = cbed.weight[j] / len(ex)
            matrix += w * columns @ columns.T
            vector[j] = w * parts(columns, residual, ok)
            with_scale += w * columns @ fit
            scale_scale += w * fit @ fit
            scale_vector[j] = w * parts(fit[None], residual, ok)[:, 0]
            continue
        columns = without_background(
            cbed, np.array(columns) * max(scale, 0.0), j)
        columns -= np.outer(columns @ s0, s0)
        residual = ex - (ex @ s0) * s0
        cc = (ex @ s0) / np.sqrt(len(ex))
        w = cbed.weight[j] / len(ex) / max(cc, 0.1)
        matrix += w * columns @ columns.T
        vector[j] = w * parts(columns, residual, ok)
    if rc.common_scale:  # the scale follows the other parameters
        matrix -= np.outer(with_scale, with_scale) / scale_scale
        vector -= np.multiply.outer(scale_vector, with_scale) / scale_scale
    return matrix, vector.reshape(-1, size)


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

    correlation_type 4 uses one smooth distortion for the whole set, and adds
    a penalty for the distortion.  Type 1 has no distortion.
    """
    expt, valid = cbed.lacbed_expt, cbed.valid
    if rc.image_processing == 2 and not rc.blur_fitted:
        fit_blur(cbed, rc)
        rc.blur_fitted = True

    n_t = len(rc.thickness)
    foms = np.ones((n_t, bloch.n_out))
    sims = []
    for i in range(n_t):
        sim = processed_simulation(cbed, rc, i)
        if rc.correlation_type == 4:
            sim = apply_distortion(cbed, rc, sim)
        sims.append(sim)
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
        rc.thickness_scan = (np.copy(rc.thickness), np.copy(foms))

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
        a, b = (without_background(cbed, v[:, :, j][ok], j)
                for v in (expt, best))
        size = b.std() + 1e-30 if scale is None else a.std() / scale
        cbed.lacbed_diff[:, :, j][ok] = a / a.std() - b / size

    if rc.plot >= 2 and n_t > 1:
        plot_thickness(rc, bloch, cbed)
    return fom


# ---------------------------------------------------------------------------
# refinement
# ---------------------------------------------------------------------------
def own_types(rc):
    """
    types of the variables that are different for each data set, if there are
    several.  The voltage is, if felix.inp has one for each.
    """
    if rc.data_sets is None:
        return ()
    voltages = {s["accelerating_voltage_kv"] for s in rc.data_sets}
    return (*(range(22, 29) if rc.separate_b else ()), 40, 42, 43, 44,
            *((41,) if len(voltages) > 1 else ()))


def variable_message(vtype):
    """Map variable type -> message string."""
    return variable_format[vtype][0]


# name, number of decimals, unit
variable_format = {
    10: ("Amplitude", 4, " V"), 11: ("Phase", 2, " degrees"),
    20: ("Atom coordinates", 5, ""), 21: ("Occupancy", 3, ""),
    22: ("B_iso", 3, " Å^2"),
    23: ("U[1,1]", 5, " Å^2"), 24: ("U[2,2]", 5, " Å^2"),
    25: ("U[3,3]", 5, " Å^2"), 26: ("U[1,2]", 5, " Å^2"),
    27: ("U[1,3]", 5, " Å^2"), 28: ("U[2,3]", 5, " Å^2"),
    30: ("Lattice parameter a", 4, " Å"), 31: ("Lattice parameter b", 4, " Å"),
    32: ("Lattice parameter c", 4, " Å"), 33: ("Lattice alpha", 4, " rad"),
    34: ("Lattice beta", 4, " rad"), 35: ("Lattice gamma", 4, " rad"),
    40: ("Convergence angle", 4, " Å^-1"), 41: ("Accelerating voltage", 2, " kV"),
    42: ("Thickness increase to the top edge", 1, " Å"),
    43: ("Thickness increase to the right edge", 1, " Å"),
    44: ("Blur", 3, " pixels"),
    50: ("Kappa", 3, ""), 51: ("Pv", 4, ""), 52: ("Charge", 3, ""),
}


def print_values(basis, rc, values, last=None, sigma=None):
    """the variables, with their uncertainty and change since the last cycle"""
    for i, value in enumerate(values):
        _, digits, unit = variable_format[rc.refined_variable_type[i]]
        text = f"    {variable_label(basis, rc, i):40s}{value:11.{digits}f}"
        if sigma is not None:
            text += f" +/- {sigma[i]:.{digits}f}"
        if last is not None:
            text += f"   change {value - last[i]:+.{digits}f}"
        print(text + unit)


def print_current_var(xtal, basis, rc, i):
    """prints a variable, with its uncertainty if there is one"""
    typ, value = rc.refined_variable_type[i], rc.refined_variable[i]
    name, digits, unit = variable_format[typ]
    atom = rc.atom_refine_flag[i]
    text = f"  Atom {atom}, {basis.atom_label[atom]}: " if atom >= 0 else "  "
    if typ in (10, 11):
        text += f"V({rc.structure_factor_names[rc.atom_refine_vec[i]]}): "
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
              24: (0.0, np.inf), 25: (0.0, np.inf),
              44: (SMALLEST_BLUR, LARGEST_BLUR), 50: (0.7, 1.6),
              51: (0.0, np.inf)}
    if not np.isfinite(x):
        raise ValueError(f"{variable_message(t)} is not a number")
    low, high = limits.get(t, (-np.inf, np.inf))
    return min(max(x, low), high), low <= x <= high


def within_limits(basis, rc, variables):
    """the nearest allowed values, including the total occupancy of a site"""
    values = np.array([variable_check(x, t)[0] for x, t in
                       zip(variables, rc.refined_variable_type)], dtype=float)
    occupancy = np.flatnonzero(rc.refined_variable_type == 21)
    site = np.array([basis.mult_occ[rc.atom_refine_flag[k]] for k in occupancy])
    for s in set(site):
        k = occupancy[site == s]
        if np.count_nonzero(basis.mult_occ == s) > 1:
            values[k] *= min(1, basis.site_occupancy[s]
                             / max(values[k].sum(), 1e-30))
    # sites that exchange atoms: there must be enough of them
    for first, second, total, m_1, m_2 in rc.exchange:
        for k in occupancy:
            if rc.atom_refine_flag[k] in first:
                n = total[first == rc.atom_refine_flag[k]][0]
                least = (n - m_2 * basis.site_occupancy[second[0]]) / m_1
                values[k] = min(max(values[k], least), n / m_1)
    # a tensor U_ij with U12^2 > U11 U22 has a negative vibration somewhere
    for i in np.flatnonzero(np.isin(rc.refined_variable_type, (26, 27, 28))):
        a, b = ((0, 1), (0, 2), (1, 2))[rc.refined_variable_type[i] - 26]
        atom = rc.atom_refine_flag[i]
        size = np.diag(basis.u_aniso[atom]).copy()
        for k in np.flatnonzero(np.isin(rc.refined_variable_type, (23, 24, 25))):
            if rc.atom_refine_flag[k] == atom and (
                    rc.variable_data is None
                    or rc.variable_data[k] == rc.variable_data[i]):
                n = rc.refined_variable_type[k] - 23
                size += (values[k] - basis.u_aniso[atom, n, n]) \
                    * np.diag(rc.atom_refine_vec[k])
        limit = 0.99 * np.sqrt(max(size[a] * size[b], 0))
        values[i] = min(max(values[i], -limit), limit)
    return values


def same_b_iso(basis, rc, j):
    """
    The atoms that have the same B_iso or U_ij as atom j: those on its site
    (rc.same_b), and on sites that are linked to it (rc.equal_b)
    """
    same = basis.mult_occ == basis.mult_occ[j] if rc.same_b \
        else np.arange(basis.n_atoms) == j
    for group in rc.equal_b:
        if basis.mult_occ[j] in basis.mult_occ[list(group)]:
            same = same | np.isin(basis.mult_occ, basis.mult_occ[list(group)])
    return same


def group_charge(basis, weight):
    """
    The value of a variable of rc.charge_groups: the charges of the atoms are
    weight times this value (as well as possible, if they are not in these
    proportions).  With equal weights and sum 1 it is the charge of the group.
    """
    charge = basis.atomic_number - basis.pc - basis.pv
    return weight @ charge / (weight @ weight)


def update_variables(xtal, basis, rc):
    """
    Puts the values in rc.refined_variable into xtal, basis and rc.
    See felixrefine.py for the types.  rc.atom_refine_flag gives the index of
    the atom in the basis for each variable (-1 if it's not an atom).

    Atoms that share a site move together, and if one occupancy is refined
    the others change to keep the total the same.
    """
    for i in range(rc.n_variables):
        if not rc.applies(i):  # of another data set
            continue
        value = float(rc.refined_variable[i])
        typ = rc.refined_variable_type[i]
        j = rc.atom_refine_flag[i]
        if typ in (10, 11):
            setattr(xtal.structure_factors[rc.atom_refine_vec[i]],
                    "amplitude" if typ == 10 else "phase", value)
        elif typ == 20:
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
            if np.any(others):
                total = basis.site_occupancy[j]
                share = basis.site_share[others]
                share = share / share.sum() if share.sum() > 0 \
                    else np.full(len(share), 1 / len(share))
                basis.occupancy[others] = share * max(
                    total - rc.refined_variable[refined].sum(), 0)
            basis.occupancy[j] = value
        elif typ == 22:
            same = same_b_iso(basis, rc, j)
            basis.u_aniso[same] = px.isotropic_u(xtal, value / (8 * np.pi**2))
        elif 23 <= typ <= 28:
            a, b = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))[typ - 23]
            # other components may have to follow, see px.allowed_u
            basis.u_aniso[j] += (value - basis.u_aniso[j, a, b]) \
                * rc.atom_refine_vec[i]
            basis.u_aniso[same_b_iso(basis, rc, j)] = basis.u_aniso[j]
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
        elif typ in (42, 43):
            rc.thickness_gradient[typ - 42] = value
        elif typ == 44:
            rc.blur_radius = value
        elif typ == 50:
            basis.kappa[rc.atom_refine_vec[i]] = value
        elif typ == 51:
            basis.pv[j] = value
        elif typ == 52:
            weight = rc.atom_refine_vec[i]
            basis.pv = np.maximum(basis.pv - weight * (
                value - group_charge(basis, weight)), 0)

    for first, second, total, m_1, m_2 in rc.exchange:
        basis.occupancy[second] = np.clip(
            (total - m_1 * basis.occupancy[first]) / m_2, 0, 1)

    j = rc.neutral_atom
    if j is not None:
        number = basis.multiplicity * basis.occupancy  # atoms in the cell
        charge = number * (basis.atomic_number - basis.pc - basis.pv)
        if number[j] > 0:
            basis.pv[j] = max(basis.pv[j] + charge.sum() / number[j], 0.0)
    elif rc.neutral_group is not None:
        number = basis.multiplicity * basis.occupancy
        charge = number @ (basis.atomic_number - basis.pc - basis.pv)
        basis.pv = np.maximum(basis.pv + rc.neutral_group * charge
                              / (number @ rc.neutral_group), 0)


def sim_fom(xtal, basis, cell, hkl, bloch, cbed, rc, variables):
    """simulation and figure of merit for an array of variables"""
    rc.refined_variable = within_limits(basis, rc, variables)
    update_variables(xtal, basis, rc)
    simulate(xtal, basis, cell, hkl, bloch, cbed, rc)
    fom = figure_of_merit(bloch, cbed, rc)
    rc.fit_log.append(fom)
    rc.param_log.append(np.copy(rc.refined_variable))
    print(f"  {rc.iter_count:3d}: figure of merit {100*fom:.3f}%, "
          f"{rc.thickness[rc.best_t]/10:.1f} nm")
    if fom < rc.best_fit:
        rc.best_fit, rc.best_var = fom, np.copy(rc.refined_variable)
        rc.best_distortion = None if cbed.distortion is None \
            else np.copy(cbed.distortion)
    return fom


def start_refinement(here):
    """prepares the experiment and clears the record of the refinement"""
    bloch, cbed, rc = here[4:]
    prepare_experiment(cbed, rc)
    g_xy = bloch.g_pool[bloch.hkl_output][:, :2]
    cbed.g_xy = g_xy / np.sqrt(np.mean(np.sum(g_xy**2, axis=1)) + 1e-30)
    rc.fit_log, rc.param_log = [], []
    rc.best_fit = np.inf


def compare_thickness(here, scan):
    """
    Figure of merit of every pattern against thickness, for the refined
    structure and the thicknesses in scan (20 nm on each side of the refined
    one if there are fewer than four).  Saves a graph and a table.
    """
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    if len(scan) < 4:
        scan = rc.refined_thickness + np.linspace(-200, 200, 17)
    rc.thickness = np.unique(np.append(scan[scan > 0], rc.refined_thickness))
    rc.n_thickness = len(rc.thickness)
    prepare_experiment(cbed, rc)
    shape = np.zeros(0) if rc.best_distortion is None else rc.best_distortion
    simulate(*here)
    foms = np.array([misfit(cbed, rc, processed_simulation(cbed, rc, i),
                            shape)[2] for i in range(rc.n_thickness)])
    rc.thickness_final = (np.copy(rc.thickness), foms)
    used = np.flatnonzero(cbed.weight)
    best = rc.thickness[np.argmin(foms[:, used], axis=0)] / 10
    print(f"Best thickness for each pattern on its own: {best.mean():.1f} nm, "
          f"standard deviation {best.std():.1f} nm")
    if rc.plot > 0:
        plot_thickness(rc, bloch, cbed, rc.thickness_final)

    name, folder = output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_thickness")
    fig = Figure(figsize=(15, 10), layout='constrained')
    draw_thickness(fig.add_subplot(), bloch, cbed, rc.thickness_final)
    fig.savefig(path + ".png", dpi=100)
    names = [px.hkl_string(bloch.hkl_indices[bloch.hkl_output[i]])
             for i in used]
    np.savetxt(path + ".txt", np.column_stack(
        (rc.thickness / 10, 100 * foms @ cbed.weight, 100 * foms[:, used])),
        fmt="%10.4f", comments="", header="Figure of merit, %\n" + " ".join(
            f"{n:>10s}" for n in ["nm", "average"] + names))
    print(f"Graph and table of figure of merit and thickness: {path}.png, .txt")


def final_simulation(here, scan):
    """
    Simulation of the refined structure with all pixels, for the refined
    thickness and the values in scan that are close to it.
    """
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    n = rc.iter_count
    binning, rc.image_binning = rc.image_binning, 1
    near = scan[np.argsort(np.abs(scan - rc.refined_thickness))[:9]]
    rc.thickness = np.unique(np.append(near, rc.refined_thickness))
    rc.n_thickness = len(rc.thickness)
    prepare_experiment(cbed, rc)
    cbed.needed = None
    if rc.best_distortion is not None:
        cbed.distortion = rc.best_distortion
    print("Final simulation, all pixels")
    # Narrow lines are not sampled well by large pixels, and more blur hides
    # that.  So the blur is found again here
    refit = rc.image_processing == 2 and binning > 1
    before, rc.blur_fitted = rc.blur_radius, rc.blur_fitted and not refit
    keep = np.copy(rc.best_var)
    fom = sim_fom(*here, np.copy(keep))
    if refit and before - rc.blur_radius > 0.2 * binning:
        print(f"  ***The blur was {before:.2f} pixels in the refinement, "
              f"because image_binning = {binning} is too coarse for the lines "
              "in these patterns.  Use a smaller value***")
    rc.best_var, rc.refined_variable = keep, np.copy(keep)
    if binning > 1:  # not quite comparable with the others
        rc.fit_log.pop()
        rc.param_log.pop()
    if abs(rc.thickness[rc.best_t] - rc.refined_thickness) > 25:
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
        if rc.applies(i):
            print_current_var(xtal, basis, rc, i)


THICKNESS_STEP = 5.0  # Angstroms, for the derivative
LARGEST_STEP = 20.0  # in one cycle, times rc.refined_variable_scale


def simulate_at(here, variables, t):
    """processed simulations at one point, for t and one step on each side"""
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    rc.thickness = t + THICKNESS_STEP * np.array([-1., 0., 1.])
    rc.n_thickness = 3
    rc.refined_variable = np.array(variables)
    update_variables(xtal, basis, rc)
    simulate(*here)
    return processed_simulation(cbed, rc, slice(None))


def find_derivatives(here, values, t, start, show=False):
    """
    dI/dp for all variables, one simulation for each.  start is the simulation
    for values and thickness t, with the same beams.  The last one, for the
    thickness, and those for its gradient and the blur are left empty, see
    easy_derivatives.
    """
    basis, rc = here[1], here[6]
    raw = np.zeros((len(values) + 1, *start.shape))
    for i in range(len(values)):
        if rc.refined_variable_type[i] in (42, 43, 44) or not rc.applies(i):
            continue
        if show:
            print(f"  Finding derivative, variable {i+1} of {len(values)}: "
                  f"{variable_label(basis, rc, i)}")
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


def easy_derivatives(rc, raw, sims):
    """
    Derivatives that need no simulations of their own: dI/dt from simulations
    for three thicknesses, from this the ones for the thickness gradient, and
    that for the blur
    """
    raw[-1] = (sims[2] - sims[0]) / (2 * THICKNESS_STEP)
    mine = np.array([rc.applies(i) for i in range(len(raw) - 1)], dtype=bool)
    for i in np.flatnonzero(mine & np.isin(rc.refined_variable_type, (42, 43))):
        where = pixel_positions(raw.shape[1])[rc.refined_variable_type[i] - 42]
        raw[i] = raw[-1] * where[:, :, None]
    for i in np.flatnonzero(mine & (rc.refined_variable_type == 44)):
        raw[i] = blur_derivative(rc, sims[1])


def correct_derivatives(scale, raw, step, change):
    """
    Broyden's method: changes the derivatives as little as possible to agree
    with the change of the simulation that a step gave.  scale has a typical
    change of each variable and of the thickness, here their uncertainties.
    A step much smaller than that says little about the derivatives.
    """
    scale = np.maximum(scale, 1e-12)
    step = step[:len(scale)]
    size = step / scale
    raw += np.multiply.outer(size / scale / (size @ size + 0.01),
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


def equations(cbed, rc, moved, raw, shape, tiles=None):
    """
    normal_equations for the variables, thickness and distortion, with the
    penalty.  raw are the derivatives before they are moved.
    Returns the matrix, the vector and the vector of each pattern.
    """
    n_p = len(raw)
    derivatives = [apply_distortion(cbed, rc, d, shape) for d in raw]
    matrix, vector = normal_equations(cbed, rc, moved, derivatives, tiles)
    prior = np.zeros(len(matrix))
    prior[n_p:] = 0.02 / rc.distortion_sigma**2
    matrix += np.diag(prior)
    total = vector.sum(axis=0)
    total[n_p:] -= prior[n_p:] * shape
    return matrix, total, vector


def pattern_parts(cbed, n_variables, n_patterns=None):
    """
    Numbers of the parts of a pattern that count as separate measurements for
    the uncertainties, None = whole patterns.

    Whole patterns are the safest, since errors of the model extend over a
    pattern.  But with n of them no more than n-1 combinations of variables
    have a scatter, so for many variables each is cut into 4 x 4 parts.
    n_patterns : if it is not the number in cbed, for several data sets
    """
    if n_variables < (n_patterns or np.count_nonzero(cbed.weight)) / 3:
        return None
    n = cbed.lacbed_expt.shape[0]
    k = np.arange(n) * 4 // n
    return k[:, None] * 4 + k


def limited_step(basis, rc, start, matrix, total, damping, held=(),
                 stretch=1.0, n_t=1):
    """
    Least-squares step from the values in start.  A variable at its limit that
    wants to go further is fixed and the others are calculated again without
    it.  Variables in the list held do not change.  The step is multiplied by
    stretch, see better_stretch.

    An atom on (or close to) a symmetric position can be moved without any
    first-order change of the patterns.  Its derivative is then only noise,
    the step that least squares gives is far too long, and more damping does
    not help since it is relative to the derivative.  So a variable does not
    change by more than LARGEST_STEP times its scale, and less with more
    damping, and the others are calculated again with it.
    Returns the new values, and the whole step (variables, n_t thicknesses, shape).
    """
    n_v, typ = len(start), rc.refined_variable_type
    n_p = n_v + n_t
    scale = np.sqrt(np.diag(matrix)) + 1e-30
    largest = np.full(len(scale), np.inf)
    largest[:n_v] = LARGEST_STEP * np.abs(rc.refined_variable_scale) \
        / (1 + 100 * damping)
    free = np.ones(len(scale), dtype=bool)
    free[list(held)] = False
    given = np.zeros(len(scale))  # steps that are fixed at the largest value
    while True:
        step = np.copy(given)
        step[free] = np.linalg.solve(
            (matrix / np.outer(scale, scale)
             + damping * np.eye(len(scale)))[np.ix_(free, free)],
            ((total - matrix @ given / stretch) / scale)[free]
            ) / scale[free] * stretch
        stuck = [i for i in np.flatnonzero(free[:n_v])
                 if step[i] != 0 and start[i] ==
                 variable_check(start[i] + step[i], typ[i])[0]]
        far = [] if stuck else \
            np.flatnonzero(free & (np.abs(step) > largest))
        if not stuck and len(far) == 0:
            break
        free[stuck] = False
        given[far] = np.sign(step[far]) * largest[far]
        free[far] = False
    # not more than one pixel and 50 Angstroms at a time
    step[n_p:] *= min(1, 1 / (np.linalg.norm(step[n_p:]) + 1e-30))
    step[n_v:n_p] = np.clip(step[n_v:n_p], -50, 50)
    trial = within_limits(basis, rc, start + step[:n_v])
    step[:n_v] = trial - start
    return trial, step


def better_stretch(stretch, gain, step, matrix, total):
    """
    The factor for the length of the next step.  Least squares does not know
    the second derivatives of the patterns.  With sharp lines it overestimates
    the curvature and the steps are much too small.  Here the curvature along
    the step is found from the gain that it gave.
    """
    slope = step @ total / stretch  # for the step without the factor
    curvature = 2 * (stretch - gain / max(slope, 1e-30)) / stretch**2
    best = 1 / curvature if curvature > 0 else np.inf
    return float(np.clip(best, 1.0, min(2 * stretch, 8.0)))


class Shares:
    """
    The weights of several data sets in a joint refinement, p.share for each p
    in sets; their sum is 1.

    A data set counts according to its number of measurements, divided by its
    misfit (if rc.data_weighting = 1).  This is the usual least-squares weight,
    1/variance, with the variance found from the fit itself.  With equal weights
    a bad data set can make the result worse than that of the good one alone.

    The weights have to stay the same while steps are compared, so they only
    change when the refinement has converged, until they agree with the misfit.
    """
    CHANGE, MOST = 0.03, 6  # smallest change, number of times

    def __init__(self, rc, sets, numbers, misfits):
        self.sets, self.numbers, self.times = sets, np.array(numbers), 0
        self.fixed = len(sets) == 1 or not rc.data_weighting
        self.set_to(self.numbers if self.fixed else self.numbers / misfits)

    def set_to(self, weight):
        for p, share in zip(self.sets, weight / np.sum(weight)):
            p.share = p.here[6].data_share = float(share)
        if len(self.sets) > 1:
            print("  Weights of the data sets: " + ", ".join(
                f"{100*p.share:.1f}%" for p in self.sets))

    def update(self, misfits):
        """new weights, returns False if they do not change"""
        weight = self.numbers / np.maximum(misfits, 1e-12)
        weight = weight / weight.sum()
        if self.fixed or self.times == self.MOST or max(
                abs(w - p.share) for w, p in zip(weight, self.sets)) < self.CHANGE:
            return False
        self.times += 1
        self.set_to(weight)
        return True


class PatternSet:
    """
    One set of LACBED patterns in refine_together, with its own thickness t,
    distortion shape and simulations.  share is its weight, see Shares,
    and place the position of its own derivatives (variables, thickness) and
    distortion in the list of all parameters.
    """

    def __init__(self, here, share=1.0):
        bloch, cbed, rc = here[4:]
        self.here, self.share, self.place = here, share, None
        if rc.correlation_type != 4:
            cbed.distortion = np.zeros(0)
        self.mine = np.array([rc.applies(i) for i in range(rc.n_variables)])
        sim_fom(*here, rc.refined_variable)
        self.two_sets = rc.accurate_beams > rc.min_strong_beams
        self.few, n_few = bloch.strong_beam_indices, bloch.n_beams
        if self.two_sets:
            choose_beams(bloch, rc, rc.accurate_beams)
            print(f"  {n_few} beams for derivatives and {bloch.n_beams} for "
                  "comparison with experiment")
        self.many = bloch.strong_beam_indices
        self.raw = None  # derivatives, before they are moved

    def start(self, values):
        """the first simulation, at the best thickness"""
        cbed, rc = self.here[5:]
        self.t = float(rc.thickness[rc.best_t])
        self.shape = np.copy(cbed.distortion)
        self.sims = self.evaluate(values, self.t, self.many)
        self.result = misfit(cbed, rc, self.sims[1], self.shape)

    def evaluate(self, values, t, beams):
        """simulations for three thicknesses"""
        self.here[4].strong_beam_indices = beams
        return simulate_at(self.here, values, t)

    def find_derivatives(self, values):
        """of the patterns, for all variables of this data set"""
        start = self.evaluate(values, self.t, self.few)[1] if self.two_sets \
            else self.sims[1]
        self.here[4].strong_beam_indices = self.few
        self.raw = find_derivatives(self.here, values, self.t, start, show=True)

    def equations(self, values, tiles):
        """see equations; also finds the derivatives that are easy"""
        xtal, basis, cbed, rc = self.here[0], self.here[1], *self.here[5:]
        rc.refined_variable = np.copy(values)
        update_variables(xtal, basis, rc)  # a step may have been rejected
        easy_derivatives(rc, self.raw, self.sims)
        return equations(cbed, rc, self.result[1], self.raw, self.shape, tiles)

    def measurements(self, tiles):
        """
        For each row of the vectors: what it measures.  The same pattern of
        two data sets with the same beam direction has the same name, since
        most errors of the model are the same in both.
        """
        bloch, rc = self.here[4], self.here[6]
        zone = [tuple(np.round(np.asarray(x, dtype=float), 6))
                for x in (rc.incident_beam_direction, rc.x_direction)]
        n = 1 if tiles is None else tiles.max() + 1
        return [(*zone, tuple(g), k)
                for g in bloch.hkl_indices[bloch.hkl_output] for k in range(n)]

    def trial(self, values, step):
        """thickness, distortion, simulations and misfit after a step"""
        cbed, rc = self.here[5:]
        own = step[self.place]
        n_p = len(self.raw)
        t = max(self.t + own[n_p-1], 2 * THICKNESS_STEP)
        shape = self.shape + own[n_p:]
        sims = self.evaluate(values, t, self.many)
        return t, shape, sims, misfit(cbed, rc, sims[1], shape)

    def accept(self, new, step, sigma):
        """uses a trial, and corrects the derivatives with it"""
        k = self.place[:len(self.raw)]
        # those for variables of other data sets stay zero
        correct_derivatives(sigma[k], self.raw, np.where(
            np.append(self.mine, True), step[k], 0), new[2][1] - self.sims[1])
        self.t, self.shape, self.sims, self.result = new


def all_equations(sets, values, size):
    """
    Least-squares equations of several data sets together, see equations.  With
    more than one, patterns that measure the same are added up in the vectors.
    """
    n_all = sum(np.count_nonzero(p.here[5].weight) for p in sets)
    matrix, total = np.zeros((size, size)), np.zeros(size)
    vectors, names = [], []
    for p in sets:
        tiles = pattern_parts(p.here[5], len(values), n_all)
        one, sum_one, vector = p.equations(values, tiles)
        matrix[np.ix_(p.place, p.place)] += p.share * one
        total[p.place] += p.share * sum_one
        vectors.append(np.zeros((len(vector), size)))
        vectors[-1][:, p.place] = p.share * vector
        names += p.measurements(tiles)
    vector = np.concatenate(vectors)
    if len(sets) > 1:
        number = {name: k for k, name in enumerate(dict.fromkeys(names))}
        added = np.zeros((len(number), size))
        np.add.at(added, [number[name] for name in names], vector)
        vector = added
    return matrix, total, vector[np.any(vector, axis=1)]


def refine_together(here, parts=None, max_cycles=30):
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

    parts : for several data sets, here for each of them, see joint.separate.
    The figure of merit is the mean of all patterns, weighted as in Shares.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    print("All parameters together")
    several = parts is not None
    n_v = rc.n_variables
    number = [np.count_nonzero(h[5].weight) for h in parts or [here]]
    sets = [PatternSet(h) for h in parts or [here]]
    n_t = len(sets)
    n_p = n_v + n_t  # all thicknesses are in front of the distortions
    if several:  # the blur may have been found
        for p in sets:
            for i in np.flatnonzero(p.mine):
                if rc.variable_data[i]:
                    rc.refined_variable[i] = p.here[6].refined_variable[i]
    best = np.copy(rc.refined_variable)
    print_values(basis, rc, best)
    size = n_p
    for k, p in enumerate(sets):
        p.start(best)
        p.place = np.concatenate((np.arange(n_v), [n_v + k],
                                  size + np.arange(len(p.shape))))
        size += len(p.shape)
    two_sets = any(p.two_sets for p in sets)
    shares = Shares(rc, sets, number, [p.result[0] for p in sets])

    def figure_of_merit_of(results):
        return sum(p.share * result[0] for p, result in zip(sets, results))

    def count():
        """simulations, of all data sets"""
        if several:
            rc.iter_count = sum(p.here[6].iter_count for p in sets)
        return rc.iter_count

    def print_sets():
        """thickness, and what each data set contributes"""
        for k, p in enumerate(sets):
            print((f"  Data set {k+1}: figure of merit {100*p.result[0]:.3f}%,"
                   " thickness " if several else "  Thickness ")
                  + f"{p.t/10:.2f} +/- {sigma[n_v+k]/10:.2f} nm")

    fom = figure_of_merit_of([p.result for p in sets])
    if several:
        print(f"  Figure of merit of all data sets {100*fom:.3f}%")
    damping, converged, stretch = 1e-3, False, 1.0
    for cycle in range(max_cycles):
        fresh = sets[0].raw is None
        if fresh:
            fom_fresh, best_fresh = fom, np.copy(best)
            damping = min(damping, 1e-3)
            for p in sets:
                if several:
                    print(f"  Data set {p.here[6].data_number}")
                p.find_derivatives(best)
        rc.refined_variable = np.copy(best)
        update_variables(xtal, basis, rc)
        matrix, total, vector = all_equations(sets, best, size)
        # uncertainty from the scatter between patterns
        spread = vector - vector.mean(axis=0)
        inverse = np.linalg.pinv(matrix, hermitian=True)
        n_g = len(vector)
        rc.covariance = covariance = inverse @ (spread.T @ spread) @ inverse \
            * n_g / max(n_g - 1, 1)
        sigma = np.sqrt(np.diag(covariance))
        accepted, held = False, []
        for _ in range(6):
            trial, step = limited_step(basis, rc, best, matrix, total, damping,
                                       held, stretch, n_t)
            # Nothing more to gain.  The figure of merit is not enough: when
            # variables are correlated (occupancies of a shared site) it
            # hardly changes, although they are still far from the best values
            # (a step can also be small because of the damping)
            small = damping < 0.02 and np.all(
                np.abs(step[:n_v]) < 0.2 * sigma[:n_v])
            if small and step @ total - step @ matrix @ step / 2 \
                    < 0.02 * abs(rc.precision):
                break
            new = [p.trial(trial, step) for p in sets]
            result = figure_of_merit_of([x[3] for x in new])
            if result <= fom:
                accepted = True
                break
            print(f"  {count():3d}: figure of merit "
                  f"{100*result:.3f}%, not better")
            held = undetermined(rc, sigma)
            if stretch > 1:  # too far
                stretch = 1.0
                continue
            if result - fom < 1e-7:
                break
            damping = max(damping * 10, 1e-3)
            if not fresh:  # better derivatives rather than a smaller step
                break
        # no need to calculate them again if nothing has changed since then
        fresh = fresh or (fom_fresh - fom < 0.1 * abs(rc.precision) and np.all(
            np.abs(best - best_fresh) < sigma[:n_v]))
        if not accepted and not fresh:
            sets[0].raw = None
            continue
        latest = [p.raw for p in sets]
        if not accepted:
            converged = True
        else:
            gain, last = fom - result, best
            stretch = better_stretch(stretch, gain, step, matrix, total)
            for p, x in zip(sets, new):
                p.accept(x, step, sigma)
            best, fom = trial, result
            damping = max(damping / 10, 1e-6)
            # finished when the improvement is small and the variables change
            # by less than their uncertainty
            converged = gain < 0.2 * abs(rc.precision) and small
            if converged and not fresh:  # make sure
                converged, sets[0].raw = False, None
                if shares.update([p.result[0] for p in sets]):
                    fom = figure_of_merit_of([p.result for p in sets])
        rc.fit_log.append(fom)
        rc.param_log.append(np.copy(best))
        print("-------------------------------")
        print(f"Cycle {len(rc.fit_log)-1}, {count()} simulations")
        if accepted:
            print(f"  Figure of merit {100*fom:.3f}%, improvement "
                  f"{100*gain:.4f}%, will stop below "
                  f"{20*abs(rc.precision):.4f}%")
            print_sets()
            print_values(basis, rc, best, last, sigma)
        else:
            print(f"  Figure of merit {100*fom:.3f}%, no more improvement")
        if converged and two_sets:  # finish with the accurate derivatives
            two_sets = False
            for p in sets:
                p.two_sets, p.few, p.raw = False, p.many, None
        elif converged and shares.update([p.result[0] for p in sets]):
            # the derivatives are still right
            fom = fom_fresh = figure_of_merit_of([p.result for p in sets])
            best_fresh, stretch = np.copy(best), 1.0
        elif converged:
            break
    else:
        print("  ***Not converged, please start again from these values***")
    print_sets()
    count()
    norm = np.outer(sigma, sigma) + 1e-30
    rc.correlation = (covariance / norm)[:n_v, :n_v]
    if n_v > 1 and (rc.write_flag > 0 or not rc.pdf_report):
        print("  Correlations between the variables:")
        print(np.round(rc.correlation, 2))
    for k, (p, raw) in enumerate(zip(sets, latest)):
        bloch, cbed, own = p.here[4:]
        bloch.strong_beam_indices = p.many
        own.refined_variable_sigma = sigma[:n_v]
        own.refined_thickness, own.thickness_sigma = p.t, sigma[n_v+k]
        own.covariance, own.correlation = covariance, rc.correlation
        specific_changes(cbed, p.here[1], own, raw, p.shape, matrix,
                         p.place[:len(raw)])
        own.best_var, own.pattern_fom = np.copy(best), p.result[2]
        own.best_fit = p.result[0]
        cbed.derivatives = raw
        own.best_distortion = p.shape if len(p.shape) else None
        own.refined_variable = np.copy(best)
        update_variables(p.here[0], p.here[1], own)
    if several:  # the structure, and a record for all of them together
        first = sets[0].here[6]
        for name in ("refined_variable_sigma", "refined_thickness",
                     "thickness_sigma", "specific"):
            setattr(rc, name, getattr(first, name))
        rc.best_var, rc.best_fit = np.copy(best), fom
        rc.pattern_fom = np.concatenate([p.result[2] for p in sets])
        here[5].weight = np.concatenate([p.share * p.here[5].weight for p in sets])
        rc.refined_variable = np.copy(best)
        update_variables(xtal, basis, rc)
    if rc.plot > 0:
        plot_progress(rc)


def undetermined(rc, sigma):
    """
    Variables that the derivatives say nothing about: the uncertainty is more
    than the largest step.  This is usually an atom on or close to a symmetric
    position, where a move in either direction gives the same change.  A step
    can then make the fit much worse, although least squares predicts nothing.
    """
    return list(np.flatnonzero(sigma[:rc.n_variables] > LARGEST_STEP
                               * np.abs(rc.refined_variable_scale)))


def quick_refit(here, held=(), fresh=False, cycles=8):
    """
    Finds the best values again after something in the model or the data has
    changed a little, starting from the refined ones and using their
    derivatives.  This takes a few simulations instead of a whole refinement.

    held  : variables (indices) that keep the value they have in rc.best_var
    fresh : calculate the derivatives again, needed if the blur is different
    Variables that are undetermined do not change either.  rc.refit_failed is
    True if no better values were found although there should be some.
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
    start, held = fom, {*held, *undetermined(rc, rc.refined_variable_sigma)}
    for _ in range(cycles):
        rc.refined_variable = np.copy(best)
        update_variables(here[0], basis, rc)
        easy_derivatives(rc, raw, sims)
        matrix, total, _ = equations(cbed, rc, moved, raw, shape)
        trial, step = limited_step(basis, rc, best, matrix, total, damping,
                                   held)
        t_new = max(t + step[n_v], 2 * THICKNESS_STEP)
        new = simulate_at(here, trial, t_new)
        result = misfit(cbed, rc, new[1], shape + step[n_v+1:])
        small = np.all(np.abs(step[:n_v]) < 0.1 * rc.refined_variable_sigma)
        # a step in the wrong direction is also used for the derivatives
        correct_derivatives(np.append(rc.refined_variable_sigma,
                                      rc.thickness_sigma),
                            raw, step, new[1] - sims[1])
        if result[0] < fom:
            best, t, shape, sims = trial, t_new, shape + step[n_v+1:], new
            fom, moved, foms = result
            damping, failed = max(damping / 10, 1e-6), 0
        else:
            damping, failed = max(damping * 30, 1e-2), failed + 1
        if small or failed == 3:
            break
    rc.refit_failed = bool(fom == start and not small)
    return best, t, fom, foms


def specific_changes(cbed, basis, rc, derivatives, shape, matrix, place=None):
    """
    The part of the change of the patterns, dI/dp, that is specific to each
    variable: what is left when everything that can be imitated by the other
    variables, thickness and distortion has been taken away.

    Least squares uses exactly this image as the mask (with + and -) to find
    each variable: step = sum(specific * difference) / sum(specific**2).  The
    size of the specific part, compared with the whole change, shows if a
    variable can be found independently of the others.  Images are in
    cbed.lacbed_sig, rc.specific has the fractions.

    With several data sets matrix is the one for all, and place has the position
    of these derivatives in it.
    """
    n_v, n_p = rc.n_variables, len(derivatives)
    place = np.arange(n_p) if place is None else place
    n_p = n_v + len(rc.data_sets or [0])
    inverse = np.linalg.pinv(matrix, hermitian=True)
    size = np.diag(inverse)[:n_v] * np.diag(matrix)[:n_v]
    rc.specific = 1 / np.sqrt(np.maximum(size, 1.0))
    moved = np.stack([apply_distortion(cbed, rc, d, shape)
                      for d in derivatives])
    # only the variables and thickness are subtracted from the images
    inverse = np.linalg.pinv(matrix[:n_p, :n_p], hermitian=True)
    cbed.lacbed_sig = np.tensordot(
        inverse[:n_v, place] / np.diag(inverse)[:n_v, None], moved, 1)
    if rc.pdf_report and rc.write_flag == 0 or rc.data_number > 1:
        return
    print("  Part of the change that is specific to each variable:")
    for i in range(n_v):
        warning = "  ***hard to separate from the others***" \
            if rc.specific[i] < 0.25 else ""
        print(f"    {variable_label(basis, rc, i)}: "
              f"{100*rc.specific[i]:.0f}%{warning}")


# ---------------------------------------------------------------------------
# test of beam numbers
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


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def output_names(xtal, rc):
    """
    name of the material for files, with the number of the data set if there are
    several, and the folder for the results
    """
    name = re.sub(r'[<>:"/\\|?*]', '_', xtal.chemical_formula)
    return name + (f"_{rc.data_number}" if rc.data_number else ""), \
        os.path.join(rc.path, rc.output_folder, name)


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
    # values and covariance, to compare with other refinements
    if rc.covariance is None or not rc.stages:
        return
    stage, n = rc.stages[-1], rc.n_variables
    with open(os.path.join(folder, f"{name}_result.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(
            names=stage.labels, types=[int(t) for t in rc.refined_variable_type],
            values=stage.values.tolist(),
            covariance=rc.covariance[:n, :n].tolist(),
            figure_of_merit=float(stage.misfit),
            thickness=float(rc.refined_thickness),
            beam=np.asarray(rc.incident_beam_direction).tolist()), f, indent=1)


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


def group_name(basis, weight):
    """name of a variable of rc.charge_groups"""
    atoms = np.flatnonzero(weight)
    names = [basis.atom_label[k] for k in atoms]
    if len(names) > 4:
        names = names[:2] + ["...", names[-1]]
    what = "charge" if np.isclose(weight.sum(), 1) and np.all(
        weight[atoms] == weight[atoms[0]]) else "scale of charges"
    return f"{what} {' '.join(names)}"


def variable_label(basis, rc, i):
    """name of variable i for graphs and text"""
    atom = rc.atom_refine_flag[i]
    label = variable_message(rc.refined_variable_type[i])
    if rc.variable_data is not None and rc.variable_data[i]:
        label += f", data {rc.variable_data[i]}"
    if rc.refined_variable_type[i] == 50 and len(rc.atom_refine_vec[i]) > 1:
        return f"{basis.atom_name[atom]}, all atoms: {label}"
    if rc.refined_variable_type[i] == 52:
        return group_name(basis, rc.atom_refine_vec[i])
    if rc.refined_variable_type[i] in (10, 11):
        label += f" {rc.structure_factor_names[rc.atom_refine_vec[i]]}"
    if rc.refined_variable_type[i] == 20:
        v = np.abs(rc.atom_refine_vec[i])
        label += " " + "".join("xyz"[k] for k in np.flatnonzero(v > 1e-6))
    return f"{basis.atom_label[atom]}: {label}" if atom >= 0 else label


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
    size[np.concatenate(bloch.strong_beam_indices)] = 40
    ax.scatter(g[:, 0], g[:, 1], s=size, c=g[:, 2], cmap='brg',
               norm=mcolors.Normalize(g[:, 2].min(), g[:, 2].max() + 1e-6))
    ax.annotate("Beam pool", xy=(5, 5), color='white',
                xycoords='axes pixels', size=24)
    ax.set_aspect('equal')
    ax.grid(True, color='grey', linestyle='--', linewidth=0.5)
    ax.set_xlabel('1/Å')
    plt.show()


def draw_thickness(ax, bloch, cbed, scan, size=1.0):
    """
    Figure of merit against thickness, a line for each pattern and red points
    for the average.  scan: thickness, figure of merit [n_thickness, n_out]
    """
    t, foms = scan
    colours = plt.cm.gnuplot(np.linspace(0, 0.95, bloch.n_out))
    styles = ['-', '-.', '--', ':']
    used = np.flatnonzero(cbed.weight)
    ax.plot(t / 10, foms @ cbed.weight, 'ro-', linewidth=3 * size,
            markersize=8 * size, zorder=5, label="average")
    for i in used:
        g = bloch.hkl_indices[bloch.hkl_output[i]]
        ax.plot(t / 10, foms[:, i], color=colours[i], linewidth=1.5 * size,
                linestyle=styles[i % 4], label=" ".join(map(str, g)))
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False,
              fontsize=11 * size, ncols=(len(used) + 32) // 32)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.tick_params(labelsize=22 * size)
    ax.set_xlabel('Thickness (nm)', size=24 * size)
    ax.set_ylabel('Figure of merit', size=24 * size)


def plot_thickness(rc, bloch, cbed, scan=None):
    """window with draw_thickness, for the last simulation if there is no scan"""
    fig, ax = plt.subplots(figsize=(15, 10), layout='constrained')
    draw_thickness(ax, bloch, cbed, scan or (rc.thickness, rc.fom_array))
    plt.show()


def plot_progress(rc):
    """figure of merit after each cycle"""
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.plot(rc.fit_log)
    finish_plot(ax, 'Iteration', 'Figure of merit', percent=True)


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

