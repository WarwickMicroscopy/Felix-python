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
import sys
import time
import traceback
import numpy as np

# felix modules
from pylix_modules import joint
from pylix_modules import pylix as px  # most calculations found here
from pylix_modules import simulate as sim  # simulation control and output
from pylix_modules import strategy as st  # variables, stages and checks
from pylix_modules import potential as pot  # structure factors and maps
from pylix_modules import report  # the report, a .pdf
from pylix_modules import figures  # for publication
from pylix_modules import corrected  # experiment without distortion
from pylix_modules import cred  # continuous rotation data
from pylix_modules import ecp  # electron channelling patterns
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
    for i in np.flatnonzero(basis.site_occupancy > 1.001):
        print(f"  ***The site of atom {i}, {basis.atom_label[i]}, has a total "
              f"occupancy of {basis.site_occupancy[i]:.3f}***")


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
    settings = px.read_inp_file(os.path.join(path, 'felix.inp'))
    rc.update_from_dict(settings)
    used = set(rc.refine_mode).union(*rc.refine_stages)
    if 'X' in used:
        raise ValueError(
            "refine_mode X (correlation analysis) no longer exists.  Every "
            "refinement gives the correlations, and the part of the change "
            "of the patterns that is specific to each variable")
    joint.data_settings(rc)  # several data sets?
    if rc.cred_file:  # the crystal turns, so these can be any directions
        rc.incident_beam_direction, rc.x_direction = [0, 0, 1], [1, 0, 0]
        rc.image_processing = 0
        if used & set('HTO'):
            raise ValueError("Refine modes H, T and O are for LACBED "
                             "patterns, not cRED data")
        if rc.plot_curves and rc.plot_curves not in report.CURVE_ORDERS:
            raise ValueError("plot_curves must be one of "
                             + ", ".join(report.CURVE_ORDERS) + ", or ''")
    elif rc.ecp:
        rc.refine_mode, rc.refine_stages = 'S', []
        # the crystal is thicker than the depth of the electrons
        rc.initial_thickness = rc.final_thickness = rc.delta_thickness = 0.0
        rc.image_processing = 0
        depths = np.ravel(rc.ecp_depth)
        if len(depths) == 0 or min(depths) < 0 or not 0 < rc.ecp_angle < 45:
            raise ValueError("ecp_depth has to be positive or 0, and ecp_angle "
                             "between 0 and 45 degrees")
        if rc.ecp_accuracy not in (0, 1):
            raise ValueError("ecp_accuracy has to be 0 or 1")
    else:
        joint.read_patterns_list(hkl, rc)
    if settings.get('refine_method', 1) != 1:
        print("  refine_method 0 (parabolas) no longer exists, using least squares")
    rc.iter_count = 0  # initialise iteration count
    rc.warnings = []

    # thickness
    sim.set_thickness(rc)
    if not rc.cred_file and (2 * rc.image_radius) % rc.image_binning != 0:
        raise ValueError("image_binning must divide the image size, "
                         f"{2*rc.image_radius} pixels")

    rc.incident_beam_direction = np.array(rc.incident_beam_direction, float)
    rc.normal = np.array(rc.normal, float)
    rc.x_direction = np.array(rc.x_direction, float)
    rc.thickness_gradient = np.array(rc.thickness_gradient, float)
    # crystallography exp(2*pi*i*g.r) to physics convention exp(i*g.r)
    rc.g_limit = rc.g_limit * 2 * np.pi

    # set up reference frames
    px.reference_frames(xtal, cell, rc)
    if not rc.cred_file:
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

    rc.refined_variable_type = np.array([], dtype=int)  # simulation only
    if 'S' in rc.refine_mode:
        print("Simulation only, S")
    else:
        if rc.refine_stages and 'O' not in rc.refine_mode:
            rc.refine_mode = rc.refine_stages[0]
        st.set_up_variables(xtal, basis, rc)
        if not rc.cred_file and 'O' not in rc.refine_mode:
            names = {1: "Pearson correlation", 4: "Pearson correlation, with "
                     "one distortion for all patterns"}
            if rc.correlation_type not in names:
                raise ValueError(
                    "correlation_type must be 4 (one smooth distortion for all "
                    "patterns) or 1 (none).  Types 0, 2, 3, 5 and 6 no longer "
                    "exist")
            if rc.correlation_type == 4 and not rc.distortion_sigma > 0:
                raise ValueError("distortion_sigma must be more than 0.  Use "
                                 "correlation_type 1 for no distortion")
            print(f"  Using {names[rc.correlation_type]}")
    if not rc.ecp:
        print(f"{rc.n_thickness} thicknesses: "
              f"{', '.join(f'{t/10:g}' for t in rc.thickness)} nm")
    return xtal, basis, cell, hkl, bloch, cbed, rc


class Log:
    """
    Everything that is printed also goes to *_log.txt, next to the results, as
    it happens.  Text from before the name is known is kept until then.
    """

    def __init__(self, stream):
        self.stream, self.file, self.text = stream, None, ""

    def write(self, text):
        self.stream.write(text)
        if self.file is None:
            self.text += text
        else:
            self.file.write(text)
            self.file.flush()

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def open(self, xtal, rc):
        name, folder = sim.output_names(xtal, rc)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{name}_log.txt")
        self.file = open(path, "w", encoding="utf-8")
        self.file.write(self.text)
        print(f"Log file: {path}")

    def close(self):
        if self.file is not None:
            self.file.close()


# ---------------------------------------------------------------------------
if __name__ == '__main__':

    start = time.time()
    # so that progress can be followed in a log file
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    sys.stdout = log = Log(sys.stdout)
    try:
        print("-----------------------------------------------------------------")
        print(f"felixrefine:  version {px.get_git()[:8]}")
        print("felixrefine:  https://github.com/WarwickMicroscopy/Felix-python")
        print("-----------------------------------------------------------------")
        xtal, basis, cell, hkl, bloch, cbed, rc = read_inputs(os.getcwd())
        log.open(xtal, rc)
        everything = (xtal, basis, cell, hkl, bloch, cbed, rc)
        print("-------------------------------")

        if rc.cred_file:
            cred.run(everything)

        elif rc.ecp:
            ecp.run(everything)

        elif rc.data_sets:
            joint.run(everything)

        elif 'O' in rc.refine_mode:
            print("*** Beam pool optimisation ***")
            sim.optimise_pool(*everything)

        elif 'S' in rc.refine_mode:
            print("Baseline simulation:")
            rc.image_binning = 1
            sim.simulate(*everything)
            # print_LACBED has options 0=sim, 1=expt, 2=difference
            sim.print_LACBED(bloch, cbed, rc, 0)
            sim.save_LACBED(xtal, bloch, cbed, rc)

        else:
            scan = np.copy(rc.thickness)
            # beam pool and list of patterns
            sim.simulate(*everything)
            sim.load_experiment(bloch, cbed, rc)
            st.compare_symmetry(xtal, rc)
            if rc.indexing_test:
                print("Other ways to index the patterns:")
                st.test_indexing(everything)
            sim.print_LACBED(bloch, cbed, rc, 1)
            st.run_stages(everything)
            sim.save_structure(xtal, basis, rc)
            st.keep_result(rc)
            if xtal.structure_factors:
                pot.save_maps(everything)
            with st.unchanged(everything):
                st.run_checks(everything)
                checks = rc.check_results
            rc.check_results = checks
            print("-------------------------------")
            sim.compare_thickness(everything, scan)
            sim.final_simulation(everything, scan)
            st.two_fold_test(everything)
            sim.print_LACBED(bloch, cbed, rc, 0)  # simulation
            sim.print_LACBED(bloch, cbed, rc, 2)  # difference expt-sim
            sim.save_LACBED(xtal, bloch, cbed, rc)
            sim.print_LACBED(bloch, cbed, rc, 3)  # specific changes
            figures.write_figures(everything)
            if rc.save_corrected:
                corrected.write_corrected(everything)
            if rc.pdf_report:
                report.write_report(everything, time.time() - start)
            if rc.plot > 0:
                if rc.scatter_factor_method > 3:
                    rc.plot = 5
                    px.electron_density(xtal, basis, rc)

        print("-----------------------------------------------------------------")
        print(f"Total time {time.time() - start:.1f} s")
        print("-----------------------------------------------------------------")
        print("|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||")
    except BaseException:  # the reason also goes to the log file
        if log.file is not None:
            traceback.print_exc(file=log.file)
        raise
    finally:
        sys.stdout = log.stream
        log.close()
