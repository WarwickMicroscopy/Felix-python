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

    # space group: the number is used if the symbol is not in our list
    symbol = next((s for s in (cif.space_group_symbol,
                               cif.space_group_name_h_m_alt,
                               cif.symmetry_space_group_name_h_m)
                   if s is not None), None)
    xtal.space_group = symbol.replace(' ', '') if symbol else "Unknown"
    if xtal.space_group in fu.space_groups:
        xtal.space_group_number = fu.space_groups[xtal.space_group]
    elif cif.space_group_it_number is not None:
        number = np.ravel(cif.space_group_it_number)[0]
        xtal.space_group_number = int(number)
    else:
        raise ValueError(f"Space group {xtal.space_group} not recognised, "
                         "please add _space_group_IT_number to the .cif")
    xtal.lattice_type = xtal.space_group[0]

    # cell, angles in radians
    xtal.cell_a, xtal.cell_b, xtal.cell_c = (
        x[0] for x in (cif.cell_length_a, cif.cell_length_b, cif.cell_length_c))
    angles = [x[0] for x in (cif.cell_angle_alpha, cif.cell_angle_beta,
                             cif.cell_angle_gamma)]
    xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma = np.radians(angles)
    # trigonal with rhombohedral axes, rather than hexagonal
    xtal.rhombohedral = (142 < xtal.space_group_number < 168
                         and abs(angles[2] - 120) > 0.01)

    # symmetry operations
    symops = cif.space_group_symop_operation_xyz \
        or cif.symmetry_equiv_pos_as_xyz
    if not symops:
        raise ValueError("Symmetry operations not found in .cif")
    xtal.symmetry_matrix, xtal.symmetry_vector = px.symop_convert(symops)

    # basis: labels as given, symbols without any charge and in the right case
    n = basis.n_atoms = len(cif.atom_site_label)
    basis.atom_label = [s.rstrip() for s in cif.atom_site_label]
    basis.atom_name = [''.join(filter(str.isalpha, s)).capitalize()
                       for s in cif.atom_site_type_symbol]
    basis.atomic_number = np.array([fu.atomic_number_map[s]
                                    for s in basis.atom_name])
    basis.wyckoff = cif.atom_site_wyckoff_symbol
    basis.atom_position = np.column_stack(
        [first_values(x) for x in (cif.atom_site_fract_x, cif.atom_site_fract_y,
                                   cif.atom_site_fract_z)])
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
        for i in (sites if 'X' in mode else one_for_each_site("occupancy")):
            add(basis.occupancy[i], 21, i)
    if 'D' in mode:
        for i in sites:
            add(basis.B_iso[i], 22, i)
    if 'E' in mode:
        for i in sites:
            for k, matrix in px.allowed_u(xtal, basis.atom_position[i]):
                a, b = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))[k]
                add(basis.u_aniso[i, a, b], 23 + k, i, matrix)
    number = xtal.space_group_number
    if 'F' in mode:
        add(xtal.cell_a, 30)
        if number < 75:  # triclinic, monoclinic, orthorhombic
            add(xtal.cell_b, 31)
        if number < 195 and not xtal.rhombohedral:
            add(xtal.cell_c, 32)
    if 'G' in mode:
        angles = [xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma]
        if xtal.rhombohedral:
            add(angles[0], 33)
        elif number < 3:
            for k in range(3):
                add(angles[k], 33 + k)
        elif number < 16:  # the one that isn't 90 degrees
            k = int(np.argmax(np.abs(np.array(angles) - np.pi/2)))
            add(angles[k], 33 + k)
        else:
            raise ValueError("The unit cell angles are fixed by symmetry")
    if 'H' in mode:
        add(rc.convergence_angle, 40)
    if 'I' in mode:
        add(rc.accelerating_voltage_kv, 41)
    if 'J' in mode:
        for i in sites:
            add(basis.pv[i], 51, i)
    if 'K' in mode:
        for i in sites:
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
