# -*- coding: utf-8 -*-
"""
Started August 2024, converted from MPI Fortran version

@author: R.Beanland@warwick.ac.uk

!  Felix is free software: you can redistribute it and/or modify
!  it under the terms of the GNU General Public License as published by
!  the Free Software Foundation, either version 3 of the License, or
!  (at your option) any later version.
!
!  Felix is distributed in the hope that it will be useful,
!  but WITHOUT ANY WARRANTY; without even the implied warranty of
!  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
!  GNU General Public License for more details.
!
!  You should have received a copy of the GNU General Public License
!  along with Felix.  If not, see <http://www.gnu.org/licenses/>

Dependencies:
    PyCifRW, https://pypi.org/project/PyCifRW/
    threadpoolctl (optional, it makes the calculation faster)

"""
# %% modules and subroutines

import os
import time
import numpy as np

# felix modules
from pylix_modules import pylix as px  # most calculations found here
from pylix_modules import simulate as sim  # simulation control and output
from pylix_modules import pylix_dicts as fu  # dictionaries
from pylix_modules import pylix_class as pc  # classes


def first_values(items):
    """cif numbers are (value, uncertainty), we only use the value"""
    return np.array([item[0] for item in items], dtype=float)


def read_crystal(path):
    """
    Reads felix.cif into xtal (unit cell, symmetry) and basis (atoms).
    """
    cif, xtal, basis = pc.Cif(), pc.Crystal(), pc.Basis()
    cif.update_from_dict(px.read_cif(os.path.join(path, 'felix.cif')))

    for formula in (cif.chemical_formula_structural, cif.chemical_formula_sum,
                    cif.chemical_formula_iupac):
        if formula is not None:
            xtal.chemical_formula = formula
            break
    print(f"Material: {xtal.chemical_formula}")

    # cell, angles in radians
    xtal.cell_a, xtal.cell_b, xtal.cell_c = (
        x[0] for x in (cif.cell_length_a, cif.cell_length_b, cif.cell_length_c))
    angles = [x[0] for x in (cif.cell_angle_alpha, cif.cell_angle_beta,
                             cif.cell_angle_gamma)]
    xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma = np.radians(angles)
    # basis: labels as given, symbols without any charge and in the right case
    n = basis.n_atoms = len(cif.atom_site_label)
    basis.atom_label = [s.rstrip() for s in cif.atom_site_label]
    basis.atom_name = [''.join(filter(str.isalpha, s)).capitalize()
                       for s in cif.atom_site_type_symbol]
    basis.type_symbol = cif.atom_site_type_symbol
    basis.atomic_number = np.array([fu.atomic_number_map[s]
                                    for s in basis.atom_name])
    basis.wyckoff = cif.atom_site_wyckoff_symbol
    basis.atom_position = np.column_stack(
        [first_values(x) for x in (cif.atom_site_fract_x, cif.atom_site_fract_y,
                                   cif.atom_site_fract_z)])

    # space group and symmetry operations
    symbols = [s for s in (cif.space_group_symbol, cif.space_group_name_h_m_alt,
                           cif.symmetry_space_group_name_h_m,
                           cif.space_group_name_h_m_full) if s]
    number = next((int(np.ravel(x)[0]) for x in (
        cif.space_group_it_number, cif.symmetry_int_tables_number)
        if x is not None), None)
    multiplicity = cif.atom_site_symmetry_multiplicity \
        or cif.atom_site_site_symmetry_multiplicity
    if multiplicity is not None:
        multiplicity = [int(m) for m in multiplicity] \
            if all(m.isdigit() for m in multiplicity) else None
    px.find_symmetry(xtal, symbols, number, cif.space_group_name_hall
                     or cif.symmetry_space_group_name_hall,
                     cif.space_group_symop_operation_xyz
                     or cif.symmetry_equiv_pos_as_xyz,
                     basis.atom_position, multiplicity)
    xtal.same_lengths, xtal.same_angles = px.cell_constraints(xtal)
    print(f"Space group: {xtal.space_group}, number {xtal.space_group_number}")

    # Wyckoff letters: those in the .cif are kept, missing ones are found
    letters = px.wyckoff_letters(xtal, basis.atom_position)
    given = basis.wyckoff or ['?'] * n
    basis.wyckoff = [new if old in ('?', '.', '') else old
                     for old, new in zip(given, letters)]
    for label, old, new in zip(basis.atom_label, basis.wyckoff, letters):
        # some .cif files have the multiplicity too, 4c
        if new != '?' and old.lstrip('0123456789') != new:
            print(f"  Wyckoff symbol of {label} is {old} in the .cif, but {new} "
                  "in the International Tables for this setting and origin")

    basis.occupancy = np.ones(n) if cif.atom_site_occupancy is None \
        else first_values(cif.atom_site_occupancy)
    basis.n_electrons = np.zeros(n)

    # kappa and pv.  Zero (or none) means use the default: kappa = 1, and pv
    # for a neutral atom
    basis.kappa, basis.pv, basis.pc = np.ones(n), np.zeros(n), np.zeros(n)
    if cif.atom_site_kappa is not None:
        kappa = first_values(cif.atom_site_kappa)
        basis.kappa = np.where(kappa < 0.5, 1.0, kappa)
    if cif.atom_site_pv is not None:
        basis.pv = first_values(cif.atom_site_pv)
    return cif, xtal, basis


def displacement_parameters(cif, xtal, basis, rc):
    """
    Thermal displacement parameters.  We use the tensor U_ij for all atoms,
    basis.u_aniso.  (Needs the reference frames.)
    """
    n = basis.n_atoms
    if cif.atom_site_b_iso_or_equiv is not None:
        basis.B_iso = first_values(cif.atom_site_b_iso_or_equiv)
    elif cif.atom_site_u_iso_or_equiv is not None:
        basis.B_iso = first_values(cif.atom_site_u_iso_or_equiv) * 8 * np.pi**2
    else:
        basis.B_iso = np.full(n, float(rc.debye_waller_constant or 0))
        if cif.atom_site_aniso_label is None:
            print("  ***No B or U in felix.cif, using debye_waller_constant "
                  f"= {rc.debye_waller_constant}***")
    basis.u_iso = basis.B_iso / (8 * np.pi**2)
    basis.u_aniso = np.array([px.isotropic_u(xtal, u) for u in basis.u_iso])

    # anisotropic displacement parameters, matched using the atom labels
    aniso = [s.rstrip() for s in cif.atom_site_aniso_label or []]
    for i, label in enumerate(basis.atom_label):
        if label not in aniso:
            continue
        print(f"  Using anisotropic atomic displacement parameters for {label}")
        j = aniso.index(label)
        for a in range(3):
            for b in range(a, 3):
                u = getattr(cif, f"atom_site_aniso_u_{a+1}{b+1}")[j][0]
                basis.u_aniso[i, a, b] = basis.u_aniso[i, b, a] = u


def find_shared_sites(xtal, basis):
    """
    Atoms within 0.05 Angstroms of each other (partial occupancy) share a
    site and get the same number in basis.mult_occ.
    """
    diff = basis.atom_position[:, None] - basis.atom_position[None]
    diff = (diff - np.round(diff)) @ xtal.t_mat_c2o.T
    close = np.linalg.norm(diff, axis=2) < 0.05
    basis.mult_occ = np.argmax(close, axis=1)  # index of the first one
    basis.site_share = np.copy(basis.occupancy)
    basis.site_occupancy = close @ basis.occupancy


def set_up_variables(xtal, basis, rc):
    """
    Makes the list of variables to refine:
    rc.refined_variable         values
    rc.refined_variable_type    what kind of variable, as follows
        10 A1 = Ug amplitude *** NOT YET IMPLEMENTED ***
        11 A2 = Ug phase *** NOT YET IMPLEMENTED ***
        20 B = atom coordinate
        21 C = occupancy
        22 D = isotropic atomic displacement parameters (ADPs)
        23-28 E = anisotropic ADPs, U11 U22 U33 U12 U13 U23
        30,31,32 F = lattice parameters
        33,34,35 G = unit cell angles
        40 H = convergence angle
        41 I = accelerating voltage, kV
        50 K = Kappa
        51 J = valence electrons
    rc.refined_variable_scale   initial step
    rc.atom_refine_flag         the index of the atom in the .cif, -1 if none
    rc.atom_refine_vec          how it changes, for coordinates and ADPs
    """
    modes = {'B': "Atomic Coordinates", 'C': "Occupancies",
             'D': "Isotropic atomic displacement parameters",
             'E': "Anisotropic atomic displacement parameters",
             'J': "valence electron population", 'K': "Kappa",
             'F': "Lattice Parameters", 'G': "Lattice Angles",
             'H': "Convergence Angle", 'I': "Accelerating Voltage"}
    mode = rc.refine_mode
    if 'A' in mode:
        raise ValueError("Structure factor refinement not yet implemented")
    unknown = set(mode) - set(modes) - set('OX')
    if unknown:
        raise ValueError(f"Refine mode {unknown} in felix.inp not recognised")
    for key, text in modes.items():
        if key in mode:
            print(f"Refining {text}, {key}")
    if ('J' in mode or 'K' in mode) and rc.scatter_factor_method < 4:
        raise ValueError("scatter_factor_method must be 4 or 5 for kappa refinement")
    sites = list(dict.fromkeys(int(i) for i in np.ravel(rc.atomic_sites)))
    if set(mode) & set('BCDEJK'):
        for i in sites:
            if not 0 <= i < basis.n_atoms:
                raise ValueError(f"atomic_site {i} selected for refinement but does not exist")
            print(f"  Refining basis atom {i}, {basis.atom_label[i]}")

    occupied = sites if rc.occupancy_sites is None \
        else [int(i) for i in np.ravel(rc.occupancy_sites)]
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
            if len(together) > 1 and i == rest and set(together) <= set(occupied):
                print(f"  Atom {i}, {basis.atom_label[i]}, has the rest of the "
                      "occupancy of its site")
            else:
                yield i

    if 'B' in mode:
        for i in one_for_each_site("coordinates"):
            moves = px.allowed_moves(xtal, basis.atom_position[i])
            if len(moves) == 0:
                print(f"  Atom {i}, {basis.atom_label[i]}, has no free coordinates")
            for v in moves:
                add(basis.atom_position[i] @ v, 20, i, v)
        # in polar space groups moving all atoms together changes nothing, so
        # one of them has to stay where it is
        if set(basis.mult_occ[sites]) == set(basis.mult_occ):
            for axis in px.row_reduce(xtal.symmetry_matrix.mean(axis=0).T)[0]:
                axis = axis / np.linalg.norm(axis)
                overlap = [abs(v[3] @ axis) if v[1] == 20 else 0
                           for v in variables]
                k = int(np.argmax(overlap))
                print(f"  Atom {variables[k][2]} fixes the origin along "
                      f"{np.round(axis, 3)}")
                del variables[k]
    if 'C' in mode:
        for i in (occupied if 'X' in mode else free_occupancies()):
            add(basis.occupancy[i], 21, i)
    if 'D' in mode:
        for i in (one_for_each_site("B_iso") if rc.same_b else sites):
            add(basis.B_iso[i], 22, i)
    if 'E' in mode:
        for i in sites:
            for k, matrix in px.allowed_u(xtal, basis.atom_position[i]):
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
    rc.neutral_atom = None
    charged = sites if rc.charge_sites is None \
        else [int(i) for i in np.ravel(rc.charge_sites)]
    if 'J' in mode:
        # a crystal has no net charge, so one atom has to balance the others
        if rc.neutral:
            rc.neutral_atom = charged[-1]
            print(f"  The charge of atom {charged[-1]}, "
                  f"{basis.atom_label[charged[-1]]}, balances the others")
            basis.multiplicity = np.array([px.site_multiplicity(
                xtal.symmetry_matrix, xtal.symmetry_vector, r)
                for r in basis.atom_position])
        for i in charged:
            if i != rc.neutral_atom:
                add(basis.pv[i], 51, i)
    if 'K' in mode:
        for i in charged:
            add(basis.kappa[i], 50, i)

    rc.n_variables = len(variables)
    if rc.n_variables == 0 and 'O' not in mode:
        raise ValueError("No refinement variables! Check refine_mode in felix.inp")
    if 'X' in mode and rc.n_variables < 2:
        raise ValueError(" ## Too few variables to correlate! ##")
    print(f"Number of independent variables = {rc.n_variables}")
    rc.refined_variable = np.array([v[0] for v in variables], dtype=float)
    rc.refined_variable_type = np.array([v[1] for v in variables], dtype=int)
    rc.atom_refine_flag = [v[2] for v in variables]
    rc.atom_refine_vec = [v[3] for v in variables]
    rc.refined_variable_scale = np.array([fu.delta[v[1]] for v in variables])
    rc.refined_variable_sigma = np.zeros(rc.n_variables)
    for i in range(rc.n_variables):
        sim.print_current_var(xtal, basis, rc, i)


def read_inputs(path):
    """
    Reads felix.cif, felix.hkl and felix.inp from a folder and prepares
    everything for a simulation.
    Returns xtal, basis, cell, hkl, bloch, cbed, rc
    """
    rc = pc.RunControl()  # felix.inp and derived variables for run control
    hkl = pc.Hkl()  # hkl file variables
    cell = pc.Cell()  # filled cell variables, from px.unique_atom_positions
    bloch = pc.Bloch()  # variables in Bloch wave calculation
    cbed = pc.Cbed()  # images

    rc.path = path
    # crystal variables and basis variables extracted from cif
    cif, xtal, basis = read_crystal(path)
    px.read_hkl_file(hkl, os.path.join(path, "felix.hkl"))
    rc.update_from_dict(px.read_inp_file(os.path.join(path, 'felix.inp')))
    rc.iter_count = 0  # initialise iteration count

    # thickness
    if rc.final_thickness > rc.initial_thickness + rc.delta_thickness \
            and 'X' not in rc.refine_mode:
        rc.thickness = np.arange(rc.initial_thickness, rc.final_thickness,
                                 rc.delta_thickness, dtype=float)
    else:
        rc.thickness = np.array([rc.initial_thickness], dtype=float)
    rc.n_thickness = len(rc.thickness)
    if (2 * rc.image_radius) % rc.image_binning != 0:
        raise ValueError("image_binning must divide the image size, "
                         f"{2*rc.image_radius} pixels")

    rc.incident_beam_direction = np.array(rc.incident_beam_direction, float)
    rc.normal = np.array(rc.normal, float)
    rc.x_direction = np.array(rc.x_direction, float)
    # crystallography exp(2*pi*i*g.r) to physics convention exp(i*g.r)
    rc.g_limit = rc.g_limit * 2 * np.pi

    # set up reference frames
    px.reference_frames(xtal, cell, rc)
    print(f"Zone axis: {rc.incident_beam_direction.astype(int)}")
    displacement_parameters(cif, xtal, basis, rc)
    find_shared_sites(xtal, basis)

    names = ("Kirkland", "Lobato", "Peng", "Doyle & Turner",
             "Coppens RHF", "Bunge RHF")
    if rc.scatter_factor_method not in range(len(names)):
        raise ValueError("No scattering factors chosen in felix.inp")
    print(f"  Using {names[rc.scatter_factor_method]} scattering factors")
    if rc.scatter_factor_method > 3:
        px.electron_density(xtal, basis, rc)
        for i, label in enumerate(basis.atom_label):
            print(f"  {label}: kappa = {basis.kappa[i]}, pv = {basis.pv[i]}, "
                  "oxidation number "
                  f"{basis.atomic_number[i]-basis.n_electrons[i]:.2f}")

    if rc.absorption_method == 0:
        print("  No absorption")
    elif rc.absorption_method == 1:
        print(f"  Proportional absorption model, set at {rc.absorption_per}%")
    elif rc.absorption_method == 2:
        print("  Bird and King absorption model, with Thomas parameterisation")
    else:
        raise ValueError("Invalid absorption method !(0,1,2) chosen in felix.inp")

    names = ("phase correlation", "Pearson correlation",
             "Pearson correlation, with a shift for each pattern",
             "dot product correlation, with a shift for each pattern",
             "Pearson correlation, with one distortion for all patterns",
             "Pearson correlation with Sobel filter",
             "Pearson correlation with mask")
    if rc.correlation_type not in range(len(names)):
        raise ValueError("Correlation type invalid in felix.inp")

    rc.refined_variable_type = np.array([], dtype=int)  # simulation only
    if 'S' in rc.refine_mode:
        print("Simulation only, S")
    else:
        set_up_variables(xtal, basis, rc)
        print(f"  Using {names[rc.correlation_type]}")
    print(f"{rc.n_thickness} thicknesses: "
          f"{', '.join(f'{t/10:g}' for t in rc.thickness)} nm")
    return xtal, basis, cell, hkl, bloch, cbed, rc


# ---------------------------------------------------------------------------
if __name__ == '__main__':

    start = time.time()
    print("-----------------------------------------------------------------")
    print(f"felixrefine:  version {px.get_git()[:8]}")
    print("felixrefine:  https://github.com/WarwickMicroscopy/Felix-python")
    print("-----------------------------------------------------------------")
    xtal, basis, cell, hkl, bloch, cbed, rc = read_inputs(os.getcwd())
    everything = (xtal, basis, cell, hkl, bloch, cbed, rc)
    print("-------------------------------")

    if 'O' in rc.refine_mode:
        print("*** Beam pool optimisation ***")
        sim.optimise_pool(*everything)

    elif 'S' in rc.refine_mode or 'X' in rc.refine_mode:
        print("Baseline simulation:")
        rc.image_binning = 1
        sim.simulate(*everything)
        # print_LACBED has options 0=sim, 1=expt, 2=difference
        sim.print_LACBED(bloch, cbed, rc, 0)
        if 'X' in rc.refine_mode:
            print("*** Correlation analysis ***")
            sim.correlations(*everything)
            sim.print_LACBED(bloch, cbed, rc, 3)  # signature
            if rc.plot > 0:
                sim.plot_correlation(rc, bloch, basis, cbed)
        sim.save_LACBED(xtal, bloch, cbed, rc)

    else:
        # beam pool and list of patterns
        sim.simulate(*everything)
        sim.load_experiment(bloch, cbed, rc)
        sim.print_LACBED(bloch, cbed, rc, 1)
        if rc.correlation_type == 6:
            px.read_mask(cbed, bloch, rc)
        print("-------------------------------")
        sim.refine(*everything)
        sim.print_LACBED(bloch, cbed, rc, 0)  # simulation
        sim.print_LACBED(bloch, cbed, rc, 2)  # difference expt-sim
        sim.save_LACBED(xtal, bloch, cbed, rc)
        sim.save_structure(xtal, basis, rc)
        if rc.refine_method == 1:
            sim.print_LACBED(bloch, cbed, rc, 3)  # specific changes
        if rc.plot > 0:
            for i in range(rc.n_variables):
                sim.plot_parameter(rc, i)
            if rc.scatter_factor_method > 3:
                rc.plot = 5
                px.electron_density(xtal, basis, rc)

    print("-----------------------------------------------------------------")
    print(f"Total time {time.time() - start:.1f} s")
    print("-----------------------------------------------------------------")
    print("|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||")
