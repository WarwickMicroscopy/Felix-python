# -*- coding: utf-8 -*-
"""
Structure factors as variables (refine mode A), and maps of the potential.

Structure factors are Fourier coefficients of the electrostatic potential in
volts, V(r) = sum of V_g exp(ig.r), including the thermal vibration but not
the absorption.  Each one is refined as an amplitude and a phase.  All
reflections that are equivalent by symmetry change together.

find_group        the equivalents of a reflection and their phases
choose_groups     the reflections to refine
apply_groups      puts the refined values into the structure factors
compare           refined values and those of the model
projection        map of the mean potential along the beam
write_xplor       map in three dimensions, for VESTA and other programs
"""
import copy
import os
from dataclasses import dataclass
import numpy as np
from scipy.constants import e, epsilon_0, h, m_e, angstrom
from pylix_modules import pylix as px
from pylix_modules import pylix_class as pc

# from the sum of scattering factors (Angstroms) to volts, divide by the
# volume of the unit cell
VOLTS = h**2 / (2 * np.pi * m_e * e * angstrom**2)
# a structure factor below this, in volts, is zero with a rounding error
ABSENT = 1e-6


@dataclass
class Group:
    """A reflection and everything that is equivalent by symmetry."""
    hkl: tuple
    members: np.ndarray  # indices [n, 3]
    factor: np.ndarray  # V[member] = factor * V, from glides and screws
    mate: np.ndarray  # True: factor * conjugate(V), Friedel's law
    fixed_phase: bool  # the symmetry only allows a change of sign
    amplitude: float = 0.0  # V
    phase: float = 0.0  # degrees
    allowed_phase: float = 0.0  # degrees, this or + 180 if fixed_phase


def find_group(xtal, g):
    """
    The equivalents of reflection g.  With an operation x' = Rx + t the
    structure factors are related by V[gR] = exp(2 pi i g.t) V[g], and since
    the potential is real V[-g] is the conjugate of V[g].
    Returns None if the reflection is forbidden.
    """
    g = np.array(g, dtype=int)
    turned = np.round(g @ xtal.symmetry_matrix).astype(int)
    factor = np.exp(2j * np.pi * (xtal.symmetry_vector @ g))
    found, fixed, allowed = {}, False, 0.0
    for new, f in zip(turned, factor):
        if tuple(new) in found and abs(found[tuple(new)][0] - f) > 1e-6:
            return None
        found[tuple(new)] = (f, False)
    for new, (f, _) in list(found.items()):
        opposite = tuple(-x for x in new)
        if opposite in found:
            fixed = True
            if new == tuple(g):  # V[-g] = f V[g], and also its conjugate
                allowed = -float(np.degrees(np.angle(found[opposite][0]))) / 2
        else:
            found[opposite] = (np.conj(f), True)
    return Group(tuple(int(x) for x in g), np.array(list(found)),
                 np.array([f for f, _ in found.values()]),
                 np.array([m for _, m in found.values()]), fixed,
                 allowed_phase=allowed)


def coefficients(xtal, basis, rc, hkl):
    """V_g of the structure in basis, for a list of indices [n, 3], in volts"""
    cell = pc.Cell()
    px.reference_frames(xtal, cell, rc)
    px.unique_atom_positions(xtal, basis, cell, rc)
    px.update_coordinates(xtal, cell)
    elastic, _ = px.structure_factors(xtal, basis, cell, rc, hkl)
    return elastic * VOLTS / abs(np.linalg.det(xtal.t_mat_c2o))


def reflections(xtal, limit, zone=None):
    """
    All indices with |g| < limit (including 2 pi), without 000, in order of
    |g|.  With zone = [u, v, w] only those at right angles to it.
    """
    g_basis = np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    # h = g.a / 2 pi, so it can't be larger than |g||a| / 2 pi
    size = [int(limit * np.linalg.norm(v) / (2 * np.pi)) for v in
            (xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m)]
    hkl = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in size],
                               indexing='ij'), axis=-1).reshape(-1, 3)
    g = np.linalg.norm(hkl @ g_basis, axis=1)
    keep = (g < limit) & (g > 1e-6)
    if zone is not None:
        keep &= np.abs(hkl @ zone) < 1e-6
    hkl, g = hkl[keep], np.round(g[keep], 6)
    # positive indices first, they are easier to read
    order = np.lexsort((-hkl[:, 2], -hkl[:, 1], -hkl[:, 0], g))
    return hkl[order]


def unique_groups(xtal, hkl):
    """groups of equivalent reflections that contain the indices in hkl"""
    done, groups = set(), []
    for g in hkl:
        if tuple(g) in done:
            continue
        group = find_group(xtal, g)
        if group is None:
            done.add(tuple(g))
            continue
        done.update(map(tuple, group.members))
        groups.append(group)
    return groups


def choose_groups(xtal, basis, rc):
    """
    The structure factors to refine: rc.ug_list, or the first rc.no_of_ugs in
    order of |g| of those at right angles to the beam (all of them for cRED
    data).  The ones with small |g| depend most on the bonding.
    Values start at those of the structure.  If that is zero, as for 222 in
    diamond, the phase is the one that the symmetry allows, and the amplitude
    can become negative.
    """
    px.reference_frames(xtal, pc.Cell(), rc)
    if len(rc.ug_list):
        groups = unique_groups(xtal, np.array(rc.ug_list, dtype=int))
    else:
        wanted, limit = int(rc.no_of_ugs or 10), 2 * np.pi * 0.5
        while True:
            groups = unique_groups(xtal, reflections(
                xtal, limit, None if rc.cred_file
                else rc.incident_beam_direction))
            if len(groups) >= wanted or limit > 2 * np.pi * 5:
                break
            limit *= 1.3
        groups = groups[:wanted]
    v = coefficients(xtal, basis, rc, np.array([g.hkl for g in groups]))
    for group, value in zip(groups, v):
        group.amplitude = float(abs(value))
        group.phase = float(np.degrees(np.angle(value)))
        if abs(value) < ABSENT:
            group.amplitude, group.phase = 0.0, group.allowed_phase
    return groups


def polar_axes(xtal):
    """directions in which the origin can be anywhere, e.g. c in R3c"""
    return px.row_reduce(xtal.symmetry_matrix.mean(axis=0).T)[0]


def fix_origin(xtal, groups):
    """
    In a polar crystal the whole structure can be moved without any effect,
    so one phase for each polar direction has to stay as it is.  Returns the
    numbers of the groups, the strongest that are suitable.
    """
    axes, chosen = polar_axes(xtal), []
    for k in np.argsort([-g.amplitude for g in groups]):
        if groups[k].fixed_phase or len(chosen) == len(axes):
            continue
        rows = np.array([groups[i].hkl for i in chosen + [int(k)]]) @ np.array(axes).T
        if np.linalg.matrix_rank(rows, tol=1e-6) == len(rows):
            chosen.append(int(k))
    return chosen


def apply_groups(groups, hkl, v, scale):
    """
    Replaces the values v of the reflections hkl [n, 3] that are in groups.
    scale converts volts to the unit of v.
    """
    place = {tuple(g): i for i, g in enumerate(np.asarray(hkl).tolist())}
    for group in groups:
        value = group.amplitude * np.exp(1j * np.radians(group.phase)) * scale
        for g, f, mate in zip(group.members.tolist(), group.factor, group.mate):
            i = place.get(tuple(g))
            if i is not None:
                v[i] = f * (np.conj(value) if mate else value)
    return v


def independent_atoms(xtal, basis, rc):
    """
    The same structure with neutral, spherical atoms.  Returns basis and rc.
    For the kappa formalism these use the same table of wave functions.
    """
    basis, rc = copy.deepcopy(basis), copy.copy(rc)
    if rc.scatter_factor_method > 3:
        rc.plot = 0
        basis.kappa = np.ones(basis.n_atoms)
        basis.pv = np.array([px.orb(z)["pv"] for z in basis.atomic_number],
                            dtype=float)
        px.electron_density(xtal, basis, rc)
    return basis, rc


def compare(here):
    """
    Refined structure factors and those of the model, a list of dictionaries.

    In a polar crystal the origin of the refined potential is moved to where
    it fits that of the model best, otherwise the difference would show an
    atom next to a hole.  phase_change and its uncertainty include this.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    groups = xtal.structure_factors
    hkl = np.array([g.hkl for g in groups])
    model = coefficients(xtal, basis, rc, hkl)
    neutral = coefficients(xtal, *independent_atoms(xtal, basis, rc), hkl)
    n = len(groups)
    # a reflection with a very small amplitude can change sign, + 180 degrees
    refined = np.array([g.amplitude * np.exp(1j * np.radians(g.phase))
                        for g in groups])
    # one that is zero in the model is compared with the phase it can have
    start = np.array([v if abs(v) >= ABSENT else
                      np.exp(1j * np.radians(g.allowed_phase))
                      for v, g in zip(model, groups)])
    change = np.degrees(np.angle(refined * np.conj(start)))
    types, vec = rc.refined_variable_type, rc.atom_refine_vec
    numbers = [[next((i for i in range(rc.n_variables) if types[i] == typ
                      and vec[i] == k), None) for k in range(n)]
               for typ in (10, 11)]
    cov = np.zeros((n, n))
    known = [k for k in range(n) if numbers[1][k] is not None]
    index = [numbers[1][k] for k in known]
    cov[np.ix_(known, known)] = rc.covariance[np.ix_(index, index)]
    free = np.array([not g.fixed_phase for g in groups])
    axes = np.array(polar_axes(xtal)).reshape(-1, 3)
    if len(axes) and free.any():
        slope = (hkl @ axes.T) * free[:, None]
        weight = np.abs(model)**2 * free
        shift = np.linalg.pinv(slope.T @ (weight[:, None] * slope)) \
            @ (slope.T * weight)
        keep = np.eye(n) - slope @ shift
        change, cov = keep @ change, keep @ cov @ keep.T
    result = []
    for k, g in enumerate(groups):
        i = numbers[0][k]
        result.append(dict(
            hkl=g.hkl, g=float(np.linalg.norm(hkl[k] @ np.array(
                [xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])) / (2 * np.pi)),
            amplitude=abs(refined[k]), sigma=rc.refined_variable_sigma[i],
            model=abs(model[k]), neutral=abs(neutral[k]),
            phase=float(np.degrees(np.angle(start[k])) + change[k]),
            phase_change=float(change[k]),
            phase_sigma=float(np.sqrt(max(cov[k, k], 0))),
            fixed_phase=g.fixed_phase,
            value=abs(refined[k]) * start[k] / abs(start[k])
            * np.exp(1j * np.radians(change[k]))))
    return result


def edge_weight(rc, rows, g):
    """
    Weight of the changes of the structure factors in a map, for |g| in 1/A.

    A sudden end at the largest refined |g| gives ripples around the atoms
    (Gibbs phenomenon) if the changes are not zero there.  So they fade out
    as cos^2 over a fraction rc.map_taper of the largest |g|, half of it on each
    side: the outermost reflections have a weight of 1/2.
    """
    end = max(r["g"] for r in rows)
    width = rc.map_taper * end
    if width <= 0:
        return np.ones_like(np.asarray(g, dtype=float))
    x = np.clip((np.asarray(g) - end + width / 2) / width, 0, 1)
    return np.cos(np.pi / 2 * x)**2


def all_reflections(here, rows, limit=None):
    """
    Structure factors for a map, [n, 3] indices and three lists: refined,
    model and neutral atoms.  Those that were not refined are as in the model,
    and the changes of the others fade out at large |g|, see edge_weight.
    limit : largest |g|, 1/A
    """
    xtal, basis, rc = here[0], here[1], here[6]
    limit = 2 * np.pi * (limit or max(1.2 * max(r["g"] for r in rows), 1.5))
    hkl = reflections(xtal, limit)
    model = coefficients(xtal, basis, rc, hkl)
    neutral = coefficients(xtal, *independent_atoms(xtal, basis, rc), hkl)
    groups = copy.deepcopy(xtal.structure_factors)
    for g, r in zip(groups, rows):
        g.amplitude, g.phase = abs(r["value"]), np.degrees(np.angle(r["value"]))
    refined = apply_groups(groups, hkl, np.copy(model), 1.0)
    size = np.linalg.norm(hkl @ np.array(
        [xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m]), axis=1) / (2 * np.pi)
    refined = model + edge_weight(rc, rows, size) * (refined - model)
    return hkl, refined, model, neutral


def full_potential(here, rows, small=0.003, largest=4.0):
    """
    Structure factors of the whole refined potential for a map: refined where
    they were refined, and those of the model up to the |g| (at most largest,
    1/A) where they are less than a fraction small of the strongest.  A map with
    only the refined ones would have strong ripples.  The mean inner potential
    is not included.  Returns hkl, values, and the last |g|.
    """
    limit = max(1.2 * max(r["g"] for r in rows), 1.5)
    while True:
        hkl, refined, *_ = all_reflections(here, rows, limit)
        xtal = here[0]
        size = np.linalg.norm(hkl @ np.array(
            [xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m]), axis=1) / (2 * np.pi)
        edge = np.abs(refined[size > 0.9 * limit]).max(initial=0)
        if edge < small * np.abs(refined).max() or limit >= largest:
            return hkl, refined, limit
        limit = min(1.25 * limit, largest)


def electron_density(xtal, hkl, v):
    """
    Structure factors of the electron density, electrons/A^3, for a change v
    of the potential in volts (Poisson's equation).
    """
    g = hkl @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    return -epsilon_0 * angstrom / e * np.sum(g**2, axis=1) * v


def projection(xtal, hkl, v, x, y):
    """
    The mean along the beam at the points x, y (Angstroms, microscope frame)
    of a function with Fourier coefficients v.  Only the reflections at right
    angles to the beam contribute.
    """
    g = hkl @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    flat = np.abs(g[:, 2]) < 1e-6
    g, v = g[flat], v[flat]
    total = np.zeros(np.broadcast(x, y).shape)
    for (g_x, g_y, _), value in zip(g, v):
        total += (value * np.exp(1j * (g_x * x + g_y * y))).real
    return total


def map_uncertainty(here, rows, x, y, density=False):
    """
    Standard deviation of the projected difference map from the covariance of
    the refined amplitudes and phases.  The part of the unit cell where the
    structure factors that were not refined matter is not included.
    """
    xtal, rc = here[0], here[6]
    images, numbers = [], []
    for i in range(rc.n_variables):
        typ, k = rc.refined_variable_type[i], rc.atom_refine_vec[i]
        if typ not in (10, 11):
            continue
        group = copy.deepcopy(xtal.structure_factors[k])
        value = rows[k]["value"]
        unit = value / (abs(value) + 1e-30) if typ == 10 \
            else 1j * np.radians(1) * value
        unit = unit * edge_weight(rc, rows, rows[k]["g"])
        group.amplitude, group.phase = abs(unit), np.degrees(np.angle(unit))
        v = apply_groups([group], group.members,
                         np.zeros(len(group.members), complex), 1.0)
        if density:
            v = electron_density(xtal, group.members, v)
        images.append(projection(xtal, group.members, v, x, y))
        numbers.append(i)
    images = np.array(images)
    cov = rc.covariance[np.ix_(numbers, numbers)]
    return np.sqrt(np.maximum(np.einsum('iab,ij,jab->ab', images, cov, images,
                                        optimize=True), 0))


def write_xplor(path, xtal, hkl, v, title, step=0.15):
    """
    A map of one unit cell with Fourier coefficients v, in the X-PLOR format
    that VESTA, Chimera, Coot and others read.  The last point in each
    direction is one step before the next unit cell.
    """
    lengths = np.array([xtal.cell_a, xtal.cell_b, xtal.cell_c])
    n = np.maximum(np.ceil(lengths / step), 2 * np.abs(hkl).max(axis=0) + 2)
    n = (2 * np.ceil(n / 2)).astype(int)
    grid = np.zeros(n, dtype=complex)
    grid[tuple((hkl % n).T)] = v
    values = np.fft.ifftn(grid).real * n.prod()
    angles = np.degrees([xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma])
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"\n{1:8d} !NTITLE\n REMARKS {title}\n")
        f.write("".join(f"{k:8d}{0:8d}{k-1:8d}" for k in n) + "\n")
        f.write("".join(f"{x:12.5E}" for x in (*lengths, *angles)) + "\nZYX\n")
        for k in range(n[2]):
            f.write(f"{k:8d}\n")
            section = values[:, :, k].ravel(order='F')  # x changes fastest
            for i in range(0, len(section), 6):
                f.write("".join(f"{x:12.5E}" for x in section[i:i+6]) + "\n")
        f.write(f"{-9999:8d}\n{values.mean():12.4E} {values.std():12.4E}\n")
    return values


def save_maps(here):
    """
    Saves the table of structure factors and the maps, next to the refined
    structure.  Returns the rows of the table.
    """
    from pylix_modules import simulate as sim  # it needs this module too
    xtal, rc = here[0], here[6]
    rows = compare(here)
    name, folder = sim.output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    start = os.path.join(folder, name)
    with open(start + "_structure_factors.txt", "w", encoding="utf-8") as f:
        f.write("# Fourier coefficients of the potential, volts and degrees, "
                "phase of exp(-ig.r).\n# model = the refined structure, neutral = "
                "the same with neutral atoms\n#  h   k   l    g(1/A)   |V|      "
                "sigma    model    neutral  phase     sigma    model\n")
        for r in rows:
            f.write("{:4d}{:4d}{:4d}".format(*r["hkl"]) + f"{r['g']:10.4f}"
                    + "".join(f"{r[k]:9.4f}" for k in
                              ("amplitude", "sigma", "model", "neutral"))
                    + f"{r['phase']:10.2f}{r['phase_sigma']:9.2f}"
                    f"{r['phase'] - r['phase_change']:10.2f}\n")
    hkl, refined, model, neutral = all_reflections(here, rows)
    for end, v, title in (
            ("refined-model", refined - model, "refined - structure model"),
            ("refined-neutral", refined - neutral, "refined - neutral atoms"),
            ("model-neutral", model - neutral, "structure model - neutral atoms")):
        write_xplor(f"{start}_{end}.xplor", xtal, hkl, v, f"Potential, V: {title}")
    hkl, full, limit = full_potential(here, rows)
    write_xplor(f"{start}_refined.xplor", xtal, hkl, full, "Potential, V: refined, "
                f"model from {max(r['g'] for r in rows):.2f} to {limit:.2f} 1/A",
                step=min(0.15, 0.4 / limit))
    # the changes should be zero where the refined structure factors end
    end = max(r["g"] for r in rows)
    outer = [r for r in rows if r["g"] > 0.8 * end]
    change = [(abs(r["value"]) - r["model"]) / max(r["sigma"], 1e-9) for r in outer]
    if len(outer) > 1 and np.sqrt(np.mean(np.square(change))) > 3:
        rc.warnings.append(
            "The outermost structure factors are still different from the model, so "
            "the maps depend on where the series ends. Refine more of them, or "
            "improve the displacement parameters first")
        print(f"  ***{rc.warnings[-1]}***")
    print(f"Structure factors and maps saved in {folder}")
    return rows
