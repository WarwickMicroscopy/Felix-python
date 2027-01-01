# -*- coding: utf-8 -*-
"""
The strategy of a refinement: which variables, in what order, and how far the
answer can be trusted.

set_up_variables  makes the list of variables for a refine_mode
test_indexing     tries the other ways to index the experimental patterns
run_stages        several refinements, each one starting from the last
run_checks        tests of the result, see the dictionary CHECKS

Nothing here is specific to one material.
"""
import copy
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import comb
import numpy as np
from pylix_modules import pylix as px
from pylix_modules import pylix_dicts as fu
from pylix_modules import potential as pot
from pylix_modules import simulate as sim


def find_exchange(xtal, basis, rc):
    """
    For cation order: two sites with the same elements, which exchange atoms
    while the composition of the crystal stays the same (rc.exchange_sites).
    Makes rc.exchange, for each pair of sites: the atoms on the first site,
    the same elements on the second one, the number of each in the unit cell,
    and the multiplicities of the two sites.
    """
    rc.exchange = []
    if 'C' not in rc.refine_mode:
        return
    for i, j in rc.exchange_sites:
        first, second = (np.flatnonzero(basis.mult_occ == basis.mult_occ[k])
                         for k in (i, j))
        names = [[basis.atomic_number[k] for k in x] for x in (first, second)]
        if set(first) & set(second) or sorted(names[0]) != sorted(names[1]) \
                or len(set(names[0])) < max(len(names[0]), 2):
            raise ValueError(f"exchange_sites: atoms {i} and {j} must be on "
                             "two different sites, each with the same elements "
                             "in the .cif (the occupancy may be 0)")
        second = second[[names[1].index(z) for z in names[0]]]
        m_1, m_2 = (px.site_multiplicity(
            xtal.symmetry_matrix, xtal.symmetry_vector, basis.atom_position[k])
            for k in (i, j))
        total = m_1 * basis.occupancy[first] + m_2 * basis.occupancy[second]
        rc.exchange.append((first, second, total, m_1, m_2))
        print(f"  Atoms {second.tolist()} exchange with {first.tolist()}, the "
              "composition stays the same")


def set_up_variables(xtal, basis, rc):
    """
    Makes the list of variables to refine:
    rc.refined_variable         values
    rc.refined_variable_type    what kind of variable, as follows
        10 A = amplitude of a structure factor, volts
        11 A = phase of a structure factor, degrees
        20 B = atom coordinate
        21 C = occupancy
        22 D = isotropic atomic displacement parameters (ADPs)
        23-28 E = anisotropic ADPs, U11 U22 U33 U12 U13 U23
        30,31,32 F = lattice parameters
        33,34,35 G = unit cell angles
        40 H = convergence angle
        41 I = accelerating voltage, kV
        42, 43 T = thickness gradient, up and right
        44 = blur of the simulation, with image_processing 2
        50 K = Kappa
        51 J = valence electrons
        52 J = charge of a group of atoms, with rc.charge_groups
    rc.refined_variable_scale   initial step
    rc.atom_refine_flag         the index of the atom in the .cif, -1 if none
    rc.atom_refine_vec          how it changes, for coordinates and ADPs, or
                                the number in xtal.structure_factors, or the
                                atoms with this kappa, or the share of each
                                atom in the charge of a group
    rc.variable_data            the number of the data set, 0 = all of them, see
                                joint.data_settings
    """
    modes = {'A': "Structure Factors", 'B': "Atomic Coordinates", 'C': "Occupancies",
             'D': "Isotropic atomic displacement parameters",
             'E': "Anisotropic atomic displacement parameters",
             'J': "valence electron population", 'K': "Kappa",
             'F': "Lattice Parameters", 'G': "Lattice Angles",
             'H': "Convergence Angle", 'I': "Accelerating Voltage",
             'T': "Thickness gradient"}
    mode = rc.refine_mode
    unknown = set(mode) - set(modes) - set('O')
    if unknown:
        raise ValueError(f"Refine mode {unknown} in felix.inp not recognised")
    print("Refining " + ", ".join(text for key, text in modes.items()
                                  if key in mode))
    if ('J' in mode or 'K' in mode) and rc.scatter_factor_method < 4:
        raise ValueError("scatter_factor_method must be 4 or 5 for kappa refinement")
    if rc.atomic_sites is None or np.size(rc.atomic_sites) == 0:
        rc.atomic_sites = list(range(basis.n_atoms))  # all of them
        if rc.occupancy_sites is None:  # only if there is a choice of atom
            rc.occupancy_sites = [i for i in range(basis.n_atoms) if
                                  np.sum(basis.mult_occ == basis.mult_occ[i]) > 1]
    sites = list(dict.fromkeys(int(i) for i in np.ravel(rc.atomic_sites)))
    if set(mode) & set('BCDEJK'):
        for i in sites:
            if not 0 <= i < basis.n_atoms:
                raise ValueError(f"atomic_site {i} selected for refinement but does not exist")

    occupied = sites if rc.occupancy_sites is None \
        else [int(i) for i in np.ravel(rc.occupancy_sites)]
    find_exchange(xtal, basis, rc)
    follow = [k for pair in rc.exchange for k in pair[1]]
    variables = []

    def add(value, typ, atom=-1, vec=None):
        variables.append((value, typ, atom, vec))

    def one_for_each_site(what):
        """leaves out atoms that share a site with another one in the list"""
        done = set()
        for i in sites:
            if basis.mult_occ[i] in done:
                print(f"  Shared site: not refining {what} of atom {i}")
            else:
                done.add(basis.mult_occ[i])
                yield i

    def free_occupancies():
        """
        The total for a site stays the same, so when all of the atoms on it
        are in the list the one with the largest occupancy takes up the rest.
        """
        for i in occupied:
            together = np.flatnonzero(basis.mult_occ == basis.mult_occ[i])
            rest = together[np.argmax(basis.occupancy[together])]
            if i in follow:  # given by the other site
                continue
            if len(together) > 1 and i == rest and set(together) <= set(occupied):
                print(f"  Atom {i}, {basis.atom_label[i]}, has the rest of the "
                      "occupancy of its site")
            else:
                yield i

    xtal.structure_factors = []  # those of the structure
    if 'A' in mode:
        xtal.structure_factors = groups = pot.choose_groups(xtal, basis, rc)
        origin = pot.fix_origin(xtal, groups)
        for k, group in enumerate(groups):
            add(group.amplitude, 10, vec=k)
            if k in origin:
                print(f"  The phase of {group.hkl} fixes the origin")
            elif not group.fixed_phase:
                add(group.phase, 11, vec=k)
    if 'B' in mode:
        for i in one_for_each_site("coordinates"):
            moves = px.allowed_moves(xtal, basis.atom_position[i])
            if len(moves) == 0:
                print(f"  Atom {i}, {basis.atom_label[i]}, has no free coordinates")
            if rc.fix_along_beam:
                seen = moves_across_beam(xtal, moves)
                if len(seen) < len(moves):
                    print(f"  Atom {i}, {basis.atom_label[i]}: not refining the "
                          "coordinate along the beam")
                moves = seen
            for v in moves:
                add(basis.atom_position[i] @ v, 20, i, v)
        # in polar space groups moving all atoms together changes nothing, so
        # one of them has to stay where it is
        if set(basis.mult_occ[sites]) == set(basis.mult_occ):
            axes = px.row_reduce(xtal.symmetry_matrix.mean(axis=0).T)[0]
            if rc.fix_along_beam:  # nothing moves that way
                axes = moves_across_beam(xtal, axes)
            for axis in axes:
                axis = axis / np.linalg.norm(axis)
                overlap = [abs(v[3] @ axis) if v[1] == 20 else 0
                           for v in variables]
                k = int(np.argmax(overlap))
                print(f"  Atom {variables[k][2]} fixes the origin along "
                      f"{np.round(axis, 3)}")
                del variables[k]
    if 'C' in mode:
        for i in free_occupancies():
            add(basis.occupancy[i], 21, i)
    follow = [basis.mult_occ[k] for group in rc.equal_b for k in group[1:]]
    if 'D' in mode:
        for i in (one_for_each_site("B_iso") if rc.same_b else sites):
            if basis.mult_occ[i] in follow:
                print(f"  Atom {i}, {basis.atom_label[i]}, has the B_iso of "
                      "another site (equal_b)")
                continue
            add(basis.B_iso[i], 22, i)
    if 'E' in mode:
        for group in rc.equal_b:
            allowed = [[(k, m.round(6).tolist()) for k, m in px.allowed_u(
                xtal, basis.atom_position[i])] for i in group]
            if any(a != allowed[0] for a in allowed):
                raise ValueError(f"equal_b in felix.inp: the sites of atoms {group} "
                                 "have different symmetry, so their U_ij can't "
                                 "be the same")
        for i in (one_for_each_site("U_ij") if rc.same_b else sites):
            if basis.mult_occ[i] in follow:
                print(f"  Atom {i}, {basis.atom_label[i]}, has the U_ij of "
                      "another site (equal_b)")
                continue
            tensors = px.allowed_u(xtal, basis.atom_position[i])
            if rc.fix_along_beam:
                tensors = u_across_beam(xtal, tensors)
            for k, matrix in tensors:
                a, b = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))[k]
                add(basis.u_aniso[i, a, b], 23 + k, i, matrix)
    if 'F' in mode:
        for axes in xtal.same_lengths:
            add((xtal.cell_a, xtal.cell_b, xtal.cell_c)[axes[0]], 30 + axes[0])
    if 'G' in mode:
        if not xtal.same_angles:
            raise ValueError("The unit cell angles are fixed by symmetry")
        for axes in xtal.same_angles:
            add((xtal.cell_alpha, xtal.cell_beta,
                 xtal.cell_gamma)[axes[0]], 33 + axes[0])
    if 'H' in mode:
        add(rc.convergence_angle, 40)
    if 'I' in mode:
        add(rc.accelerating_voltage_kv, 41)
    if 'T' in mode:
        add(rc.thickness_gradient[0], 42)
        add(rc.thickness_gradient[1], 43)
    if rc.image_processing == 2 and variables and 'O' not in mode:
        add(rc.blur_radius, 44)
    rc.neutral_atom = rc.neutral_group = rc.charge_sigma = None
    charged = sites if rc.charge_sites is None \
        else [int(i) for i in np.ravel(rc.charge_sites)]
    if 'J' in mode:
        basis.multiplicity = np.array([px.site_multiplicity(
            xtal.symmetry_matrix, xtal.symmetry_vector, r)
            for r in basis.atom_position])
    if 'J' in mode and rc.charge_groups:
        for weight in charge_weights(basis, rc):
            add(sim.group_charge(basis, weight), 52, vec=weight)
    elif 'J' in mode:
        # a crystal has no net charge, so one atom has to balance the others
        if rc.neutral:
            rc.neutral_atom = charged[-1]
            print(f"  The charge of atom {charged[-1]}, "
                  f"{basis.atom_label[charged[-1]]}, balances the others")
        for i in charged:
            if i != rc.neutral_atom:
                add(basis.pv[i], 51, i)
    if 'K' in mode:
        for i in charged:
            same = [k for k in charged if rc.same_kappa and
                    basis.atomic_number[k] == basis.atomic_number[i]] or [i]
            if i == same[0]:
                add(np.mean(basis.kappa[same]), 50, i, np.array(same))

    rc.structure_factor_names = [" ".join(map(str, g.hkl)) for g in
                                 xtal.structure_factors]
    # some are different for each data set, the copies are for the others
    n_data, types = len(rc.data_sets or [0]), sim.own_types(rc)
    own = [v for v in variables if v[1] in types]
    rc.variable_data = [int(v[1] in types) for v in variables] \
        + [n for n in range(2, n_data + 1) for _ in own]
    variables += own * (n_data - 1)
    rc.n_variables = len(variables)
    if rc.n_variables == 0 and 'O' not in mode:
        raise ValueError("No refinement variables! Check refine_mode in felix.inp")
    rc.refined_variable = np.array([v[0] for v in variables], dtype=float)
    rc.refined_variable_type = np.array([v[1] for v in variables], dtype=int)
    rc.atom_refine_flag = [v[2] for v in variables]
    rc.atom_refine_vec = [v[3] for v in variables]
    rc.refined_variable_scale = np.array([fu.delta[v[1]] / (
        np.abs(v[3]).max() if v[1] == 52 else 1) for v in variables])
    rc.refined_variable_sigma = np.zeros(rc.n_variables)
    print(f"{rc.n_variables} variables: "
          + ", ".join(variable_names(basis, rc)[0]))
    if rc.write_flag > 0 or not rc.pdf_report:
        for i in range(rc.n_variables):
            sim.print_current_var(xtal, basis, rc, i)


def charge_weights(basis, rc):
    """
    The groups of atoms in rc.charge_groups, as the share of each atom in the
    charge.  A list of atoms: they all have the same charge, and the variable
    is their sum.  A dictionary {atom: charge}: the variable is the scale of
    these charges.

    The crystal has no net charge (rc.neutral), so the last of the groups that
    has one is not refined, but balances the others.
    """
    result, done = [], set()
    for group in rc.charge_groups:
        atoms = [int(k) for k in group]
        if not atoms or not all(0 <= k < basis.n_atoms for k in atoms):
            raise ValueError(f"charge_groups in felix.inp: {group} has atoms that "
                             "do not exist")
        if done & set(atoms) or len(set(atoms)) < len(atoms):
            raise ValueError("charge_groups in felix.inp: an atom can only be "
                             "in one group")
        done |= set(atoms)
        weight = np.zeros(basis.n_atoms)
        weight[atoms] = list(group.values()) if isinstance(group, dict) \
            else 1 / len(atoms)
        if not weight.any():
            raise ValueError("charge_groups in felix.inp: all charges of "
                             f"{group} are zero")
        result.append(weight)
    if rc.neutral:
        number = basis.multiplicity * basis.occupancy
        net = [k for k, w in enumerate(result)
               if abs(number @ w) > 1e-6 * (number @ np.abs(w))]
        if len(net) == 1:
            raise ValueError("charge_groups in felix.inp: only one group has a net "
                             "charge, so nothing can balance it")
        charge = number * (basis.atomic_number - basis.pc - basis.pv)
        if net:
            rc.neutral_group = result.pop(net[-1])
            print(f"  The {sim.group_name(basis, rc.neutral_group)} balances "
                  "the others")
        elif abs(charge.sum()) > 1e-3 * number.sum():
            print("  ***The atoms in felix.cif have a net charge***")
    return result


def atom_charges(here):
    """
    Charges of all atoms and their uncertainties, from the covariance of the
    variables; the same for the groups in rc.charge_groups, for one of the
    atoms with the smallest multiplicity.  Kept for the report in
    rc.charge_sigma.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    n = rc.n_variables
    groups = [list(g) for g in rc.charge_groups]
    sums = np.zeros((len(groups), basis.n_atoms))
    for row, g in zip(sums, groups):
        row[g] = basis.occupancy[g] * basis.multiplicity[g] \
            / basis.multiplicity[g].min()
    slope = np.zeros((basis.n_atoms, n))
    with unchanged(here):
        for i in np.flatnonzero(np.isin(rc.refined_variable_type, (51, 52))):
            ends = []
            for d in (0.01, -0.01):
                rc.refined_variable = np.array(rc.best_var, dtype=float)
                rc.refined_variable[i] += d
                sim.update_variables(xtal, basis, rc)
                ends.append(np.copy(basis.pv))
            slope[:, i] = (ends[1] - ends[0]) / 0.02
        rc.refined_variable = np.array(rc.best_var, dtype=float)
        sim.update_variables(xtal, basis, rc)
        charge = basis.atomic_number - basis.pc - basis.pv
    covariance = slope @ rc.covariance[:n, :n] @ slope.T
    rc.charge_sigma = np.sqrt(np.maximum(np.diag(covariance), 0))
    print("Charges of the atoms" + (" and of the groups" if groups else ""))
    for name, q, s in zip(basis.atom_label, charge, rc.charge_sigma):
        print(f"    {name:12s}{q:+8.3f} +/- {s:.3f}")
    for g, q, s in zip(groups, sums @ charge, np.sqrt(np.maximum(np.diag(
            sums @ covariance @ sums.T), 0))):
        print(f"    {' '.join(basis.atom_label[k] for k in g)}: {q:+.3f} +/- {s:.3f}")
    return charge, rc.charge_sigma


def seen_across_beam(moves, size, effect):
    """
    Leaves out the changes that can't be seen along the beam, which may be a
    combination of the variables: with the beam along [110] neither x nor y is
    along it, but x + y is.

    moves : the variables, one in each row
    size : the same changes in Angstroms, in the microscope frame
    effect : what can be seen of them, for the atom in felix.cif and all of its
        equivalents.  (In a cubic crystal along [111] one atom moves along the
        beam, but the others don't.)

    Variables that have no effect on their own are left out.  If there is still
    a combination without effect, the others are replaced by the combinations
    at right angles to it.
    """
    alone = np.linalg.norm(effect, axis=1) >= 0.01 * np.linalg.norm(size, axis=1)
    moves, size, effect = moves[alone], size[alone], effect[alone]
    if len(moves) == 0:
        return moves
    r = np.linalg.inv(np.linalg.qr(size.T)[1])
    _, s, v = np.linalg.svd((effect.T @ r))
    n = np.count_nonzero(s >= 0.01)
    return moves if n == len(moves) else v[:n] @ r.T @ moves


def moves_across_beam(xtal, moves):
    """the moves (fractional coordinates) that are not along the beam"""
    if len(moves) == 0:  # an atom at a fixed position, or no polar axis
        return moves
    direct = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    effect = np.einsum('ij,mjk,nk->nmi', direct, xtal.symmetry_matrix,
                       moves)[:, :, :2]
    effect = effect.reshape(len(moves), -1) / np.sqrt(len(xtal.symmetry_matrix))
    seen = seen_across_beam(moves, moves @ direct.T, effect)
    return px.right_angles(seen) if len(seen) else seen


def u_across_beam(xtal, tensors):
    """
    Leaves out the components of U_ij that only change the vibration along the
    beam.  Takes and returns a list like that of px.allowed_u.
    """
    if not tensors:
        return tensors
    # U_ij refers to the axes a* a etc., so that h U h.T is (2 pi g.u)^2 / 2
    stars = np.column_stack((xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m))
    direct = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    to_microscope = direct * np.linalg.norm(stars, axis=0)
    index = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    a = direct @ xtal.symmetry_matrix @ np.linalg.inv(direct) @ to_microscope
    u = np.array([m for _, m in tensors])
    size = (to_microscope @ u @ to_microscope.T).reshape(len(u), -1)
    effect = np.einsum('mij,njk,mlk->nmil', a, u, a)[:, :, :2, :2]
    effect = effect.reshape(len(u), -1) / np.sqrt(len(a))
    moves = np.array([[m[i] for i in index] for m in u])
    seen = seen_across_beam(moves, size, effect)
    result = []
    for row, k in zip(*px.row_reduce(seen)):
        matrix = np.zeros((3, 3))
        for value, (i, j) in zip(row, index):
            matrix[i, j] = matrix[j, i] = value
        result.append((k, matrix))
    return result


def warn(rc, text):
    """prints a warning and keeps it for the report"""
    text = rc.set_name + text
    print(f"  ***{text}***")
    if text not in rc.warnings:
        rc.warnings.append(text)


# ---------------------------------------------------------------------------
# indices of the experimental patterns
# ---------------------------------------------------------------------------
def compare_symmetry(xtal, rc):
    """
    The symmetry of the calculated patterns (from felix.cif, the beam direction
    and the surface normal) should be the same as that found in the data.
    """
    n = len(sim.beam_symmetries(xtal, grid=False))
    if rc.data_symmetry and n != rc.data_symmetry:
        why = "the model is too symmetric (space group, or a tilted specimen?)" \
            if n > rc.data_symmetry else "the data have been averaged with too " \
            "much symmetry, or x_direction is not along a mirror line"
        warn(rc, f"The data have {rc.data_symmetry} symmetry operations and the "
             f"calculation {n}: {why}")
    return n


def possible_indexing(xtal, bloch):
    """
    The other ways to index the patterns.  The lattice often has more symmetry
    than the crystal, e.g. +c and -c of a polar crystal.  Then the positions of
    the discs can't tell them apart, only the intensities can.
    Returns 2x2 matrices that turn (x, y), starting with the identity.
    """
    g = bloch.g_pool[bloch.hkl_output]
    direct = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    crystal = [R[:2, :2] for R, _ in sim.beam_symmetries(xtal, grid=False)]
    found = [np.eye(2)]
    for swap in (np.eye(2), np.array([[0., 1.], [1., 0.]])):
        for signs in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            turn = np.diag(signs).astype(float) @ swap
            turned = np.column_stack((g[:, :2] @ turn.T, g[:, 2]))
            index = turned @ direct / (2 * np.pi)
            if np.abs(index - np.round(index)).max() > 0.1:
                continue  # not a symmetry of the lattice
            if not any(np.allclose(turn, R @ other)
                       for R in crystal for other in found):
                found.append(turn)
    return found


def paired_difference(cbed, first, second):
    """
    Mean of first - second (figures of merit of each pattern) and its standard
    error from the scatter between patterns.
    """
    w, d = cbed.weight, first - second
    n = max(np.count_nonzero(w), 2)
    mean = w @ d
    return mean, np.sqrt(np.sum((w * (d - mean))**2) * n / (n - 1))


def test_indexing(here):
    """
    Compares the starting simulation with the experiment for each possible
    way to index the patterns, and uses the best if it is clearly better.
    Needs cbed.lacbed_sim for a range of thickness.
    """
    xtal, bloch, cbed, rc = here[0], here[4], here[5], here[6]
    present = np.count_nonzero(np.any(cbed.lacbed_expt_raw != 0, axis=(0, 1)))
    rows, patterns = [], []
    g = bloch.hkl_indices[bloch.hkl_output]
    size = bloch.g_pool_mag[bloch.hkl_output]
    order = np.argsort(size)
    order = order[size[order] > 1e-6]
    second = next((k for k in order if np.linalg.matrix_rank(
        g[[order[0], k]]) == 2), order[0])
    for turn in possible_indexing(xtal, bloch):
        same = np.allclose(turn, np.eye(2))
        n = present if same else sim.load_experiment(bloch, cbed, rc, turn, xtal)
        new = sim.turned_indices(xtal, bloch.g_pool[bloch.hkl_output], turn)
        name = "as given" if same else ", ".join(
            f"{px.hkl_string(g[k])} becomes {px.hkl_string(new[k])}"
            for k in dict.fromkeys((int(order[0]), int(second))))
        if n < 0.8 * present:
            print(f"  {name}: not tried, too few patterns ({n})")
            continue
        cbed.distortion = None
        sim.start_refinement(here)
        fom = sim.figure_of_merit(bloch, cbed, rc)
        rows.append(dict(name=name, turn=turn, misfit=fom,
                         thickness=rc.thickness[rc.best_t], used=False))
        patterns.append(rc.fom_array[rc.best_t])
        print(f"  Indices {name}: figure of merit {100*fom:.2f}%, "
              f"{rc.thickness[rc.best_t]/10:.0f} nm")
    best = int(np.argmin([row["misfit"] for row in rows]))
    ranked = np.argsort([row["misfit"] for row in rows])
    if len(rows) > 1:
        gain, error = paired_difference(cbed, patterns[ranked[1]],
                                        patterns[ranked[0]])
        if gain < 2 * error:
            warn(rc, "The starting structure can't tell which indexing is right. "
                 "The indices are used as given; try again with a better model")
            best = 0
        elif best:
            warn(rc, f"The patterns have been indexed again: {rows[best]['name']}")
    rows[best]["used"] = True
    if best:
        sim.load_experiment(bloch, cbed, rc, rows[best]["turn"], xtal)
    else:
        sim.load_experiment(bloch, cbed, rc)
    cbed.distortion = None
    rc.indexing = rows
    return rows


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
@dataclass
class Stage:
    """The result of one refinement."""
    mode: str
    note: str = ""
    labels: list = field(default_factory=list)
    keys: list = field(default_factory=list)  # (type, atom, number)
    values: np.ndarray | None = None
    sigma: np.ndarray | None = None
    thickness: float = 0.0
    thickness_sigma: float = 0.0
    misfit: float = 0.0
    patterns: np.ndarray | None = None
    gain: float | None = None  # compared with the stage before
    gain_error: float = 0.0
    better: int = 0  # number of patterns that match better
    log: list = field(default_factory=list)
    simulations: int = 0
    seconds: float = 0.0


def variable_names(basis, rc):
    """
    Short names for all the variables, and keys that identify them in
    different stages: (type, atom, number).
    """
    names, keys = [], []
    for i in range(rc.n_variables):
        typ, atom = int(rc.refined_variable_type[i]), rc.atom_refine_flag[i]
        name = {20: "", 21: "occupancy", 22: "B", 30: "a", 31: "b", 32: "c",
                33: "alpha", 34: "beta", 35: "gamma", 40: "convergence angle",
                41: "voltage", 42: "thickness, to the top",
                43: "thickness, to the right", 44: "blur", 50: "kappa", 51: "valence",
                52: "charge"}.get(typ)
        if typ == 20:
            v = rc.atom_refine_vec[i]
            axis = np.flatnonzero(np.abs(v) > 1e-6)
            name = "".join("xyz"[k] for k in axis)
        elif typ in (10, 11):
            g = rc.structure_factor_names[rc.atom_refine_vec[i]]
            name = f"{'|V|' if typ == 10 else 'phase'} {g}"
        elif name is None:
            name = "U" + ("11", "22", "33", "12", "13", "23")[typ - 23]
        elif typ == 52:
            name = sim.group_name(basis, rc.atom_refine_vec[i])
        number = sum(k[:2] == (typ, atom) for k in keys)
        keys.append((typ, atom, number))
        label = basis.atom_label[atom] if atom >= 0 else ""
        if typ == 50 and len(rc.atom_refine_vec[i]) > 1:
            label = basis.atom_name[atom]
        if rc.variable_data is not None and rc.variable_data[i]:
            name += f", data {rc.variable_data[i]}"
        names.append(f"{label} {name}".strip())
    return names, keys


MOST_BEAMS = 800  # auto_beams stops here


def enough_beams(here):
    """
    Compares the starting simulation with one that has 1.5 times as many beams,
    at the best thickness, and gives a warning if they are different.  Heavy
    atoms, thick crystals and short zone axes need more beams, and with too few
    the wrong structure can fit best.  A superlattice (cation order) needs about
    twice as many, since its weak reflections are also beams.

    With rc.auto_beams the number is increased until the difference is small.
    Returns the difference, a figure of merit between the two simulations.
    """
    bloch, cbed, rc = here[4:]
    with unchanged(here):
        sim.start_refinement(here)
        sim.figure_of_merit(bloch, cbed, rc)
        t, images = rc.thickness[rc.best_t], []
        rc.min_strong_beams = max(rc.min_strong_beams, rc.accurate_beams)
        rc.accurate_beams = 0
        bloch.strong_beam_indices = None
        for more in (False, True):
            if more:
                more_beams(here, 1.5)
            images.append(sim.simulate_at(here, rc.refined_variable, t)[1])
            number = bloch.n_beams
        # differences count in the same way as those from the experiment
        cbed.lacbed_expt = images[1]
        difference = cbed.weight @ sim.mismatch(cbed, rc, images[0])
    print(f"Number of beams: with {number} strong beams the simulation changes "
          f"by {100*difference:.2f}% (as a figure of merit)")
    if difference > 0.003 and rc.auto_beams and number < MOST_BEAMS:
        more_beams(here, 1.5)
        bloch.strong_beam_indices = None
        print(f"  Using {rc.min_strong_beams} strong beams from a pool of "
              f"{rc.min_reflection_pool}")
        return enough_beams(here)
    if difference > 0.003:
        warn(rc, f"There are too few beams: with {number} the simulation changes "
             f"by {100*difference:.1f}%. Increase min_strong_beams (or accurate_beams) "
             "and min_reflection_pool")
    return difference


def two_fold_test(here, number=100, limit=0.02):
    """
    Checks that there are enough beams, pattern by pattern, after the last
    simulation.

    In a crystal with a mirror perpendicular to the beam, or if only the zero
    order Laue zone matters, reciprocity gives each pattern a 2-fold axis about
    its own centre: I_g(k) = I_g(-g-k).  Exchanging beams h and g-h turns one
    into the other, so this is lost if h is in the calculation and g-h is not.

    The two intensities are calculated at random points, and again with 1.5
    times as many beams.  If the symmetry improves there were too few beams; if
    not, the crystal does not have it.  The change between the calculations
    finds too few beams in any crystal.  Differences are 1 - correlation,
    without blur.  Returns [n_out, 3]: loss, loss with more beams, change.
    """
    bloch, cbed, rc = here[4:]
    with unchanged(here):
        edge, t = 2 * np.pi * rc.convergence_angle, rc.refined_thickness
        g = bloch.g_pool[bloch.hkl_output][:, :2]
        names = [px.hkl_string(h) for h in bloch.hkl_indices[bloch.hkl_output]]
        random, points, owner = np.random.default_rng(1), [], []
        for j in range(bloch.n_out):
            k = random.uniform(-edge, edge, (40 * number, 2))
            # both must be in the pattern, and the first where there are data
            k = k[np.all(np.abs(k + g[j]) < edge, axis=1)]
            if cbed.valid is not None:
                n = len(cbed.valid)
                row = ((1 - k[:, 0] / edge) / 2 * n).astype(int).clip(0, n - 1)
                column = ((1 + k[:, 1] / edge) / 2 * n).astype(int).clip(0, n - 1)
                k = k[cbed.valid[row, column, j] > 0]
            points.append(k[:number])
            owner.append(np.full(len(points[-1]), j))
        owner = np.concatenate(owner)
        points = np.concatenate(points)
        both, values, beams = np.concatenate((points, -g[owner] - points)), [], []
        for more in (False, True):
            if more:
                more_beams(here, 1.5)
                sim.prepare_beams(here)
            beams.append(bloch.n_beams)
            found = sim.intensities_at(here, both, t)[
                np.arange(len(both)), np.tile(owner, 2)]
            values.append(found.reshape(2, -1))
    (a, b), (c, d) = values

    def differ(x, y, j):
        mine = owner == j
        if mine.sum() < 30:
            return np.nan
        return 1 - np.corrcoef(x[mine], y[mine])[0, 1]
    table = np.array([[differ(a, b, j), differ(c, d, j), differ(a, c, j)]
                      for j in range(len(g))])
    lost, still, change = table.T
    print(f"2-fold symmetry of the simulated patterns about their centres, "
          f"with {beams[0]} and {beams[1]} strong beams")
    print("  (1 - correlation of equivalent points, without blur), worst patterns:")
    shown = [j for j in np.argsort(-np.nan_to_num(np.maximum(lost, change)))
             if np.isfinite(lost[j])][:6]
    for j in shown:
        print(f"    {names[j]:>12}  lost {100*lost[j]:6.2f}%, with more beams "
              f"{100*still[j]:6.2f}%; change {100*change[j]:6.2f}%")
    few = np.flatnonzero((change > limit) | ((lost > limit) & (still < 0.5 * lost)))
    real = np.flatnonzero((lost > limit) & (change < limit) & (still > 0.8 * lost))
    if len(few):
        warn(rc, f"There are too few beams for {len(few)} of {len(g)} patterns (worst "
             f"{names[few[np.argmax(change[few])]]}): increase min_strong_beams "
             "and min_reflection_pool and refine again")
    if len(real):
        print(f"  {len(real)} patterns have no 2-fold axis with more beams either: "
              "this crystal has no mirror perpendicular to the beam")
    if not len(few) and not len(real):
        print("  There are enough beams")
    return table


def measured_groups(here):
    """
    Mode A: a warning for structure factors without a pattern of their own.
    They only have an effect by multiple scattering, are not determined well
    and collect errors of the others.  Returns their indices.
    """
    xtal, bloch, cbed, rc = here[0], here[4], here[5], here[6]
    patterns = bloch.hkl_indices[bloch.hkl_output][np.asarray(cbed.weight) > 0]
    seen = set(map(tuple, patterns.astype(int).tolist()))
    missing = [g.hkl for g in xtal.structure_factors
               if not seen & set(map(tuple, g.members.tolist()))]
    if missing:
        warn(rc, "Structure factors without a pattern are refined: "
             + ", ".join(" ".join(map(str, g)) for g in missing)
             + ". Use ug_list to choose those that were measured")
    return missing


def select_groups(here):
    """
    Mode A: chooses the structure factors that the patterns can determine, out
    of those in rc.ug_list, or the first rc.no_of_ugs.

    The derivatives of the patterns give the effect of each one, and the
    uncertainties of all of them together, before anything is refined.  The
    worst are left out one after the other, until all amplitudes have an
    uncertainty less than rc.ug_max_sigma volts.  Leaving one out changes the
    others if they are correlated.  The limit is in volts, not relative, because
    a small structure factor can be measured well.

    Without a pattern of its own a structure factor only has an effect by
    multiple scattering.  That can be strong enough to measure it, but errors
    of the model matter more, so the limit is three times lower.
    """
    xtal, basis, bloch, cbed, rc = here[0], here[1], here[4], here[5], here[6]
    groups = xtal.structure_factors
    patterns = bloch.hkl_indices[bloch.hkl_output][np.asarray(cbed.weight) > 0]
    seen = set(map(tuple, patterns.astype(int).tolist()))
    n_v, shape = rc.n_variables, np.copy(cbed.distortion)
    fom = sim.sim_fom(*here, rc.refined_variable)
    t = float(rc.thickness[rc.best_t])
    print(f"Effect of {len(groups)} structure factors on the patterns "
          f"(figure of merit {100*fom:.2f}%)")
    sims = sim.simulate_at(here, rc.refined_variable, t)
    moved = sim.misfit(cbed, rc, sims[1], shape)[1]
    raw = sim.find_derivatives(here, rc.refined_variable, t, sims[1])
    sim.easy_derivatives(rc, raw, sims)
    matrix, _, vector = sim.equations(cbed, rc, moved, raw, shape,
                                      sim.pattern_parts(cbed, n_v))
    vector = vector[np.any(vector, axis=1)]
    spread, n_g = vector - vector.mean(axis=0), len(vector)
    owner = np.full(len(matrix), -1)  # the structure factor of each variable
    amplitude = np.zeros(len(groups), dtype=int)
    for i in range(n_v):
        if rc.refined_variable_type[i] in (10, 11):
            owner[i] = rc.atom_refine_vec[i]
            if rc.refined_variable_type[i] == 10:
                amplitude[owner[i]] = i

    def uncertainty(chosen):
        k = np.flatnonzero((owner < 0) | np.isin(owner, chosen))
        inverse = np.linalg.pinv(matrix[np.ix_(k, k)], hermitian=True)
        cov = inverse @ (spread[:, k].T @ spread[:, k]) @ inverse \
            * n_g / max(n_g - 1, 1)
        sigma = np.zeros(len(matrix))
        sigma[k] = np.sqrt(np.diag(cov))
        # without any effect the inverse is zero, and so is sigma
        sigma[np.diag(matrix) < 1e-12 * np.diag(matrix).max()] = np.inf
        return sigma[amplitude]

    chosen, reason = list(range(len(groups))), {}
    limit = np.array([rc.ug_max_sigma if seen & set(map(
        tuple, g.members.tolist())) else rc.ug_max_sigma / 3 for g in groups])
    last = np.full(len(groups), np.nan)
    while chosen:
        sigma = uncertainty(chosen)
        last[chosen] = sigma[chosen]
        worst = max(chosen, key=lambda k: sigma[k] / limit[k])
        if sigma[worst] <= limit[worst]:
            break
        chosen.remove(worst)
        reason[worst] = "not determined" if limit[worst] == rc.ug_max_sigma \
            else "no pattern, not determined"
    # change of the figure of merit if |V| changes by 0.1 V, nothing else
    effect = 0.5 * 0.1**2 * np.diag(matrix)[amplitude]
    rc.ug_table = [dict(hkl=g.hkl, volts=g.amplitude, effect=float(effect[k]),
                        sigma=float(last[k]), used=k in chosen,
                        reason=reason.get(k, "")) for k, g in enumerate(groups)]
    print("    h   k   l     |V|   effect of 0.1 V   expected sigma")
    for k, r in enumerate(rc.ug_table):
        print("  " + "".join(f"{x:4d}" for x in r["hkl"])
              + f"{r['volts']:8.3f}{100*r['effect']:13.4f} %{r['sigma']:13.3f} V  "
              + (r["reason"] or "refined"
                 + ("" if limit[k] == rc.ug_max_sigma else ", no pattern")))
    if not chosen:
        raise ValueError("None of the structure factors can be determined to "
                         f"{rc.ug_max_sigma} V, increase ug_max_sigma")
    rc.ug_list = [list(groups[k].hkl) for k in chosen]
    set_up_variables(xtal, basis, rc)
    return rc.ug_table


def run_stages(here, start=None, refine=None):
    """
    Refines the modes in rc.refine_stages one after the other, or just
    rc.refine_mode.  Each stage starts from the result of the one before, and
    the improvement of each pattern shows if the extra variables are needed.

    With several stages, the ones before the first that refines charge (J, K)
    use neutral atoms, to have something to compare the charge with.

    start, refine : for cRED data and for several data sets, what to use instead
    of sim.start_refinement and sim.refine_together
    """
    patterns = refine is None
    begin, fit = start or sim.start_refinement, refine or sim.refine_together
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    modes = list(rc.refine_stages) or [rc.refine_mode]
    method = rc.scatter_factor_method
    charged = [bool(set(mode) & set("JK")) for mode in modes]
    results = rc.stages = []
    if patterns and 'A' not in modes[0]:
        enough_beams(here)
    for n, mode in enumerate(modes):
        clock, count = time.time(), rc.iter_count
        neutral = method > 3 and any(charged) and not any(charged[:n+1])
        rc.scatter_factor_method = 0 if neutral else method
        rc.refine_mode = mode
        stage = Stage(mode, note="neutral atoms" if neutral else "")
        print("-------------------------------")
        print(f"Stage {n+1} of {len(modes)}: {mode}  {stage.note}")
        if n:
            rc.thickness = np.array([rc.refined_thickness])
            rc.n_thickness = 1
            bloch.strong_beam_indices = None  # choose for this structure
            basis.B_iso = px.equivalent_b(xtal, basis.u_aniso)
            set_up_variables(xtal, basis, rc)
        begin(here)
        if patterns and 'A' in mode and rc.ug_max_sigma > 0:
            select_groups(here)
            sim.start_refinement(here)
        elif patterns and 'A' in mode:
            measured_groups(here)
        fit(here)
        stage.labels, stage.keys = variable_names(basis, rc)
        stage.values = np.copy(rc.best_var)
        stage.sigma = np.copy(rc.refined_variable_sigma)
        stage.thickness = rc.refined_thickness
        stage.thickness_sigma = rc.thickness_sigma
        stage.misfit, stage.patterns = rc.best_fit, np.copy(rc.pattern_fom)
        stage.log = list(rc.fit_log)
        stage.simulations = rc.iter_count - count
        stage.seconds = time.time() - clock
        text = f"Stage {n+1}: figure of merit {100*stage.misfit:.3f}%"
        if n:
            last = results[-1]
            stage.gain, stage.gain_error = paired_difference(
                cbed, last.patterns, stage.patterns)
            present = cbed.weight > 0
            stage.better = int(np.sum((stage.patterns < last.patterns)[present]))
            text += (f", improved by {100*stage.gain:.3f} +/- "
                     f"{100*stage.gain_error:.3f}%, {stage.better} of "
                     f"{present.sum()} patterns are better")
            extra = [k for k in stage.keys if k not in last.keys]
            # the chance that this many patterns are better by accident
            n_p = int(present.sum())
            chance = sum(comb(n_p, k) for k in
                         range(stage.better, n_p + 1)) / 2**n_p
            if extra and stage.gain < 2 * stage.gain_error and chance > 0.02:
                warn(rc, f"The extra variables of stage {n+1} ({mode}) don't "
                     "improve the fit significantly")
        print(text)
        results.append(stage)
    if len(modes) > 1:
        rc.scatter_factor_method = method
    if 'J' in modes[-1]:
        atom_charges(here)
    limits(rc, basis, xtal)
    return results


def limits(rc, basis, xtal):
    """warnings about the values of the variables after the last stage"""
    names, _ = variable_names(basis, rc)
    typical = {22: (0.05, 3.0), 50: (0.8, 1.2)}
    direct = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    for i, name in enumerate(names):
        value, typ = rc.best_var[i], rc.refined_variable_type[i]
        low, high = typical.get(typ, (-np.inf, np.inf))
        if typ == 50 and basis.atomic_number[rc.atom_refine_flag[i]] == 1:
            high = 1.4  # bonded hydrogen is smaller than the free atom
        if not low <= value <= high:
            warn(rc, f"{name} = {value:.3g} is not a likely value")
        if typ == 20:
            size = np.linalg.norm(direct @ rc.atom_refine_vec[i])
            if rc.refined_variable_sigma[i] * size > 0.1:
                warn(rc, f"{name} has no effect on these patterns (uncertainty "
                     f"{rc.refined_variable_sigma[i]*size:.1f} Å), its value means "
                     "nothing. Keep it fixed, see fix_along_beam")
        if any(sim.variable_check(value + d, typ)[0] == value
               for d in (-1e-4, 1e-4)):
            warn(rc, f"{name} = {value:.3g} is at the end of its range")
        if rc.specific is not None and rc.specific[i] < 0.1:
            warn(rc, f"{name}: only {100*rc.specific[i]:.0f}% of its effect is "
                 "different from that of the other variables together")


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
@contextmanager
def unchanged(here):
    """everything has its old value again afterwards"""
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    saved = [copy.deepcopy(vars(x)) if x is xtal or x is basis
             else dict(vars(x)) for x in here]
    lists = {k: list(v) for k, v in vars(rc).items()
             if k in ("fit_log", "param_log") and v is not None}
    try:
        yield
    finally:
        warnings = rc.warnings
        for x, old in zip(here, saved):
            vars(x).clear()
            vars(x).update(old)
        for k, v in lists.items():
            setattr(rc, k, v)
        rc.warnings = warnings


def more_beams(here, factor):
    """uses a larger pool and more strong beams"""
    bloch, rc = here[4], here[6]
    rc.min_strong_beams = int(factor * max(rc.min_strong_beams,
                                           rc.accurate_beams))
    rc.accurate_beams = 0
    rc.min_reflection_pool = int(factor * max(rc.min_reflection_pool,
                                              rc.min_strong_beams))
    bloch.hkl_indices = bloch.strong_beam_indices = None


def simulated_data(here):
    """
    Makes experimental data from the refined structure: more beams, the same
    noise, background, distortion and missing pixels as the real data.
    """
    cbed, rc = here[5], here[6]
    n = rc.image_binning
    with unchanged(here):
        more_beams(here, 1.4)
        shape = np.zeros(0) if rc.best_distortion is None \
            else rc.best_distortion
        clean = sim.apply_distortion(cbed, rc, sim.simulate_at(
            here, rc.best_var, rc.refined_thickness)[1], shape)
        data = np.zeros_like(cbed.lacbed_expt)
        random = np.random.default_rng(1)
        common = sim.one_scale(cbed, clean) if rc.common_scale else None
        for j in np.flatnonzero(cbed.weight):
            ok, real = cbed.valid[:, :, j], cbed.lacbed_expt[:, :, j]
            s = clean[:, :, j]
            a = np.polyfit(s[ok], real[ok], 1)[0] if common is None else common
            new = a * s + real[ok].mean() - a * s[ok].mean()
            new += random.normal(0, sim.noise_level(real, ok), new.shape)
            data[:, :, j] = np.where(real == 0, 0, np.where(new == 0, 1e-6, new))
        full = np.repeat(np.repeat(data, n, axis=0), n, axis=1)
        full[cbed.lacbed_expt_raw == 0] = 0
    return full


def away(here, seed):
    """
    A different starting point: every variable 5 sigma (at least a tenth of the
    usual step) from the refined value, up or down, and 3 nm of thickness.
    """
    basis, rc = here[1], here[6]
    size = np.maximum(5 * rc.refined_variable_sigma,
                      0.1 * rc.refined_variable_scale)
    size = np.minimum(size, 3 * rc.refined_variable_scale)
    signs = np.random.default_rng(seed).choice([-1, 1], len(size))
    return sim.within_limits(basis, rc, rc.best_var + signs * size)


def full_refit(here, start):
    """a complete refinement from other values"""
    rc = here[6]
    rc.refined_variable = np.array(start)
    rc.thickness = np.array([rc.refined_thickness + 30.0])
    rc.n_thickness = 1
    sim.start_refinement(here)
    sim.refine_together(here)
    return rc.best_var, rc.refined_thickness, rc.best_fit, rc.pattern_fom


def check_patterns(here):
    """leaves out a quarter of the patterns in turn"""
    cbed, rc = here[5], here[6]
    used = np.flatnonzero(cbed.weight)
    for part in range(4):
        with unchanged(here):
            weight = np.copy(cbed.weight)
            weight[used[part::4]] = 0
            cbed.weight = weight / weight.sum()
            yield (f"without patterns {part+1}, {part+5}, ...",
                   *sim.quick_refit(here))


OWN_SCALE = "a separate scale for each pattern"


def check_model(here):
    """changes what is assumed to be known: absorption, blur, tables, scale"""
    basis, xtal, cbed, rc = here[1], here[0], here[5], here[6]
    changes = []
    if rc.absorption_method == 2:
        changes += [(f"absorption {100*x:+.0f}%", dict(absorption_scale=(1 + x)
                     * rc.absorption_scale)) for x in (-0.1, 0.1)]
    if rc.image_processing == 1:  # otherwise it is refined
        changes += [(f"blur {x:+.1f} pixels", dict(blur_radius=max(
            rc.blur_radius + x, 0))) for x in (-0.2, 0.2)]
    if rc.common_scale:
        changes += [(OWN_SCALE, dict(common_scale=0))]
    other = {0: 1, 1: 0, 2: 0, 3: 0, 4: 5, 5: 4}[rc.scatter_factor_method]
    names = ("Kirkland", "Lobato", "Peng", "Doyle & Turner", "Coppens", "Bunge")
    changes += [(f"scattering factors of {names[other]}",
                 dict(scatter_factor_method=other))]
    for name, new in changes:
        with unchanged(here):
            for key, value in new.items():
                setattr(rc, key, value)
            try:
                yield (name, *sim.quick_refit(
                    here, fresh="blur_radius" in new))
            except (ValueError, KeyError) as error:
                print(f"  {name}: not possible, {error}")


def check_beams(here):
    """1.5 times as many beams"""
    with unchanged(here):
        more_beams(here, 1.5)
        result = sim.quick_refit(here)
        yield (f"{here[4].n_beams} strong beams", *result)


def check_start(here):
    """the whole refinement again, from a different starting point"""
    with unchanged(here):
        yield ("different start", *full_refit(here, away(here, 1)))


def check_recover(here):
    """
    Simulated data, with known values (the refined ones), refined from a
    different starting point.  Shows if the method can find the right answer.
    """
    cbed, rc = here[5], here[6]
    data = simulated_data(here)
    with unchanged(here):
        start = away(here, 2)
        cbed.lacbed_expt_raw = data
        yield ("simulated data", *full_refit(here, start))


def check_profile(here):
    """
    Keeps one variable at different values while the others are refined.  The
    range over which the misfit hardly changes is what the data allow.
    """
    rc = here[6]
    chosen = [int(i) - 1 for i in rc.profile_variables]
    if not chosen:
        chosen = list(np.flatnonzero(rc.refined_variable_type == 21)) \
            or [int(np.argmin(rc.specific))]
    names, _ = variable_names(here[1], rc)
    for i in chosen:
        for k in (-4, -2, 2, 4):
            with unchanged(here):
                values = np.copy(rc.best_var)
                values[i] += k * rc.refined_variable_sigma[i]
                rc.best_var = sim.within_limits(here[1], rc, values)
                if rc.best_var[i] != values[i]:
                    continue
                yield (f"{names[i]} = {values[i]:.4g}",
                       *sim.quick_refit(here, held=[i]))


CHECKS = {'patterns': check_patterns, 'model': check_model,
          'beams': check_beams, 'start': check_start,
          'recover': check_recover, 'profile': check_profile}


def keep_result(rc):
    """the values after the last stage, to compare the checks with"""
    rc.best_var_final = np.copy(rc.best_var)
    rc.sigma_final = np.copy(rc.refined_variable_sigma)
    rc.misfit_final = rc.best_fit


def run_checks(here):
    """
    Does the checks in rc.checks after the last stage.  Each gives values of
    the variables, which are kept with the misfit in the list rc.check_results.
    """
    cbed, rc = here[5], here[6]
    unknown = set(rc.checks) - set(CHECKS)
    if unknown:
        raise ValueError(f"checks {sorted(unknown)} in felix.inp not known, "
                         f"they are {list(CHECKS)}")
    rc.check_results = []
    if not rc.checks:
        return []
    reference = np.copy(rc.pattern_fom)
    for kind in rc.checks:
        print("-------------------------------")
        print(f"Check '{kind}': {' '.join(CHECKS[kind].__doc__.split())}")
        for name, values, t, fom, patterns in CHECKS[kind](here):
            change = (values - rc.best_var_final) \
                / np.maximum(rc.sigma_final, 1e-30)
            gain, error = paired_difference(cbed, patterns, reference)
            rc.check_results.append(dict(
                kind=kind, name=name, values=np.copy(values), thickness=t,
                misfit=fom, worse=gain, error=error, change=change))
            worst = int(np.argmax(np.abs(change)))
            print(f"  {name}: figure of merit {100*fom:.3f}%, largest change "
                  f"{change[worst]:+.1f} sigma, "
                  f"{variable_names(here[1], rc)[0][worst]}")
            if rc.refit_failed:
                warn(rc, f"Check '{name}' found no better values, so it does "
                     "not show how much the variables depend on this")
    judge(here)
    return rc.check_results


def judge(here):
    """warnings that follow from the checks"""
    rc = here[6]
    names, _ = variable_names(here[1], rc)
    limit = {'patterns': 3, 'model': 2, 'beams': 1, 'start': 1, 'recover': 3}
    text = {'patterns': "depends on which patterns are used",
            'model': "changes with {}",
            'beams': "needs more beams",
            'start': "depends on the starting point",
            'recover': "is not found correctly from simulated data"}
    for row in rc.check_results:
        for i in np.flatnonzero(np.abs(row["change"])
                                > limit.get(row["kind"], np.inf)):
            warn(rc, f"{names[i]} {text[row['kind']].format(row['name'])} "
                 f"({row['change'][i]:+.1f} sigma)")
        if row["name"] == OWN_SCALE:  # always better, but not by this much
            if row["misfit"] < 0.7 * rc.misfit_final:
                warn(rc, "The patterns are not on the same intensity scale: "
                     "use common_scale = 0")
        elif row["kind"] == "model" and row["worse"] < -max(
                3 * row["error"], 0.02 * rc.misfit_final):
            warn(rc, f"The fit is better with {row['name']}")
