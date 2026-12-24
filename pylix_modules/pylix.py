import ast
import glob
import re
import numpy as np
from scipy.constants import c
from scipy.special import gammaln
from CifFile import CifFile
import struct
from pylix_modules import simulate as sim  # simulation control and output
from pylix_modules import pylix_dicts as fu
import os
import sys
import shutil
import subprocess


def read_inp_file(filename):
    """
    Reads in the file felix.inp and assigns values based on text labels.
    Each line in the file should have the format: variable_name = value.
    The order of variables in the file does not matter.

    Parameters:
    filename (str): The path to the input file.
    Returns:
    inp_dict: A dictionary with variable names and values.
    """

    # Dictionary to store the variable values
    inp_dict = {}

    try:
        with open(filename, 'r') as file:
            for line in file:
                line = line.strip()
                if not line or '=' not in line:
                    continue

                # Split the line into variable name and value
                var_name, var_value = line.split('=', 1)
                var_name = var_name.strip()
                var_value = var_value.strip()
                inp_dict[var_name] = ast.literal_eval(var_value)

    except FileNotFoundError:
        raise ValueError(f"File not found: {filename}")
    except IOError as e:
        raise ValueError(f"IO error ({e}) reading file: {filename}")

    return inp_dict


def read_hkl_file(hkl, filename):
    """
    Reads in the file felix.hkl and returns the list of reflexions to output

    Parameters:
    filename (str): The path to the input file.
    Returns:
    hkl.input_hkls, hkl.i_obs, hkl.sigma_obs altered in place
    """
    input_hkls = []
    i_obs = []
    sigma_obs = []

    cRED = False  # cRED data has Iobs & sigma as extra columns
    with open(filename, 'r') as file:
        # Check the first line to decide the file structure
        first_line = file.readline().strip()
        if ',' in first_line.split(']')[-1]:  # comma after ]
            cRED = True
        # Go back to the beginning of the file
        file.seek(0)

        for line in file:
            # Remove brackets and split the line
            line = line.strip().replace('[', '').replace(']', '').replace(',', '')
            if line:  # skip blank lines
                parts = line.split()

                # Extract Miller indices
                g_ = list(parts[0:3])
                input_hkls.append(g_)

                if cRED:  # Extract g, i_obs and sigma_obs
                    intensity = float(parts[3])
                    sigma = float(parts[4])
                    i_obs.append(intensity)
                    sigma_obs.append(sigma)

    # Convert lists to numpy arrays
    input_hkls = np.array(input_hkls, dtype=int)
    # remove [0,0,0] if it is present
    mask = ~np.all(input_hkls == 0, axis=1)
    hkl.input_hkls = input_hkls[mask]
    hkl.i_obs = np.array(i_obs) if cRED else None
    hkl.sigma_obs = np.array(sigma_obs) if cRED else None

    return


def extract_cif_parameter(item):
    """
    Parses a value string with uncertainty, e.g., '8.6754(3)',
    and returns the value and uncertainty as floats.
    - item (str): The string containing the value with uncertainty.
    Returns:
    - tuple: A tuple containing the value and the uncertainty as floats.
    """

    # Check if the value contains an uncertainty part (i.e., contains '(')
    if '(' in item and ')' in item:
        value_str, pm_str = item.split('(')
        value_str = value_str.strip()  # Remove any extra spaces
        pm_str = pm_str.strip(')')  # Remove the closing parenthesis
    else:
        # If no uncertainty is provided, return zero pm
        value_str = item
        pm_str = None
    if value_str in ('.', '?'):  # not applicable, not known
        value = 0.0
    else:
        value = float(value_str)

    # uncertainty
    if pm_str:
        # Number of decimal places in the main value string
        decimal_places = max(value_str[::-1].find('.'), 0)
        pm = int(pm_str) * (10 ** -decimal_places)
    else:
        pm = 0

    return value, pm


def read_cif(filename):
    """
    Extracts and returns the names and values of specified items in a
    CIF file, names omit the initial underscore, values in a dictionary

    Args: filename (str): The path to the CIF file

    Returns: cif_dict (dictionary): variable names and their values, as a
        tuple if numeric with a given uncertainty
    """
    # the dictionary to be returned
    cif_dict = {}

    cf = CifFile(filename)
    data_block_names = cf.keys()
    data_block = cf[data_block_names[0]]

    # NB cif keys are converted to all lower case
    # numeric items to be returned
    numeric_items = [
        "_symmetry_int_tables_number",
        "_space_group_it_number",
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
        "_cell_volume",
        "_atom_type_oxidation_number",
        "_atom_site_pv",
        "_atom_site_kappa",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_b_iso_or_equiv",
        "_atom_site_u_iso_or_equiv",
        "_atom_site_occupancy",
        "_atom_site_aniso_u_11",
        "_atom_site_aniso_u_22",
        "_atom_site_aniso_u_33",
        "_atom_site_aniso_u_12",
        "_atom_site_aniso_u_13",
        "_atom_site_aniso_u_23"]
    # string items to be returned
    string_items = [
        "_space_group_name_h-m_alt",
        "_symmetry_space_group_name_h-m",
        "_symmetry_space_group_name_hall",
        "_chemical_formula_structural",
        "_chemical_formula_iupac",
        "_chemical_formula_sum",
        "_symmetry_equiv_pos_as_xyz",
        "_space_group_symop_operation_xyz",
        "_atom_type_symbol",
        "_atom_site_wyckoff_symbol",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_aniso_label",
        "_atom_site_aniso_type_symbol"]

    # extract numeric values and uncertainties, add them to the dictionary
    for item in numeric_items:
        if item in data_block.keys():
            value_list = []
            var_name = item.lstrip('_')
            param = data_block[item]
            # is it a single value
            if isinstance(param, str):
                cif_dict[var_name] = extract_cif_parameter(param)
            # or is it a list
            elif isinstance(param, list):
                for val in param:
                    # issue where first call comes back as a nested list
                    # can't see why that happens!
                    data = extract_cif_parameter(val)
                    value_list.append(data)
                cif_dict[var_name] = value_list

    # extract strings, add them to the dictionary
    for item in string_items:
        if item in data_block.keys():
            var_name = item.lstrip('_')
            param = data_block[item]
            # is it a single value
            if isinstance(param, str):
                cif_dict[var_name] = param
            # or is it a list
            elif isinstance(param, list):
                value_list = ([])
                for val in param:
                    value_list.append(val)
                cif_dict[var_name] = value_list

    # modify to remove invalid characters
    original_keys = list(cif_dict.keys())
    for key in original_keys:
        new_key = key.replace('-', '_')
        if new_key != key:
            cif_dict[new_key] = cif_dict[key]
            del cif_dict[key]

    # tidy up cell parameters that have been read as lists not tuples
    # I feel there should be a more elegant way of fixing this issue!
    for key in list(cif_dict):
        if key.startswith('cell_') and isinstance(cif_dict[key], list):
            cif_dict[key] = cif_dict[key][0]

    # tidy up chemical formula
    if "chemical_formula_structural" in cif_dict:
        cif_dict['chemical_formula_structural'] = \
            re.sub(r'(?<!\d)1(?!\d)', '',
                   cif_dict['chemical_formula_structural'].replace(' ', ''))
    if "chemical_formula_sum" in cif_dict:  # preferred
        cif_dict['chemical_formula_sum'] = \
            re.sub(r'(?<!\d)1(?!\d)', '',
                   cif_dict['chemical_formula_sum'].replace(' ', ''))

    return cif_dict


def symop_convert(symop_xyz):
    """
    Converts symmetry operations such as '-y+1/2, x, z+0.25' to a matrix and
    a vector.  A leading number (as in some .cif files) is ignored.
    """
    mat = np.zeros((len(symop_xyz), 3, 3))
    vec = np.zeros((len(symop_xyz), 3))
    for i, symop in enumerate(symop_xyz):
        symop = re.sub(r"^\s*\d+\s+", "", symop.strip().strip("'\""))
        parts = symop.lower().replace(' ', '').split(',')
        if len(parts) != 3:
            raise ValueError(f"Symmetry operation not understood: {symop}")
        for j, part in enumerate(parts):
            terms = re.findall(r"([+-]?)(\d*\.?\d*)(?:/(\d+))?\*?([xyz]?)", part)
            for sign, number, divisor, axis in terms:
                if not number and not axis:
                    continue
                value = float(number or 1) / float(divisor or 1)
                value = -value if sign == '-' else value
                if axis:
                    mat[i, j, 'xyz'.index(axis)] += value
                else:
                    vec[i, j] += value
    return mat, vec


def unique_atom_positions(xtal, basis, cell, rc):
    """
    Fills the unit cell by applying the symmetry operations to the basis.

    cell.basis_atom_index and cell.symop_index record which basis atom and
    which operation gave each atom, everything else follows from these.
    Atoms that share a site (partial occupancy) are kept separate.
    """
    tol = 1e-4  # fractional coordinates; .cif files often have 4 decimals
    rotated = np.einsum('ijk,lk->ilj', xtal.symmetry_matrix,
                        basis.atom_position)
    position = (rotated + xtal.symmetry_vector[:, None, :]) % 1.0
    position[(position < 1e-6) | (position > 1 - 1e-6)] = 0.0

    # displacement tensors: beta = N U N transforms as R beta R^T, with N the
    # lengths of the reciprocal lattice vectors (true for any unit cell)
    n = np.linalg.norm(xtal.t_mat_cr2or, axis=0)
    beta = basis.u_aniso * np.outer(n, n)
    R = xtal.symmetry_matrix
    beta = np.einsum('iab,lbc,idc->ilad', R, beta, R)

    atoms, symops = [], []
    for j in range(basis.n_atoms):
        kept = []
        for i in range(len(R)):
            delta = np.array([position[k, j] for k in kept]).reshape(-1, 3) \
                - position[i, j]
            delta -= np.round(delta)
            if not np.any(np.all(np.abs(delta) < tol, axis=1)):
                kept.append(i)
        symops += kept
        atoms += [j] * len(kept)
    atoms, symops = np.array(atoms), np.array(symops)

    cell.n_atoms = len(atoms)
    cell.basis_atom_index = atoms
    cell.symop_index = symops
    cell.atom_position = position[symops, atoms]
    cell.u_aniso = beta[symops, atoms] / np.outer(n, n)
    cell.atom_label = np.array(basis.atom_label)[atoms]
    cell.atom_name = np.array(basis.atom_name)[atoms]
    cell.occupancy = np.array(basis.occupancy)[atoms]
    cell.atomic_number = np.array(basis.atomic_number)[atoms]


def isotropic_u(xtal, u_iso):
    """
    The tensor U_ij (.cif convention) of an isotropic displacement u_iso.
    It only has zero off-diagonal terms when the cell angles are 90 degrees.
    """
    unit = xtal.t_mat_cr2or / np.linalg.norm(xtal.t_mat_cr2or, axis=0)
    return u_iso * (unit.T @ unit)


def row_reduce(matrix):
    """reduced row echelon form without empty rows, and the pivot columns"""
    matrix = np.array(matrix, dtype=float)
    row, pivots = 0, []
    for column in range(matrix.shape[1]):
        if row == len(matrix):
            break
        best = row + np.argmax(np.abs(matrix[row:, column]))
        if abs(matrix[best, column]) < 1e-6:
            continue
        matrix[[row, best]] = matrix[[best, row]]
        matrix[row] /= matrix[row, column]
        for k in range(len(matrix)):
            if k != row:
                matrix[k] -= matrix[k, column] * matrix[row]
        pivots.append(column)
        row += 1
    return matrix[:row], pivots


def site_symmetry(xtal, position):
    """rotation matrices of the operations that leave a position unchanged"""
    moved = np.einsum('ijk,k->ij', xtal.symmetry_matrix, position) \
        + xtal.symmetry_vector - position
    same = np.all(np.abs(moved - np.round(moved)) < 1e-3, axis=1)
    if not np.any(same):
        raise ValueError("The symmetry operations do not include x, y, z")
    return xtal.symmetry_matrix[same]


def allowed_moves(xtal, position):
    """
    The directions in which an atom can move without changing its site
    symmetry, as unit vectors in fractional coordinates.

    They follow from the symmetry operations that leave the atom where it is:
    the mean of their matrices projects any displacement onto the allowed
    ones.  So this works for all space groups, settings and origins, and for
    any of the equivalent positions.
    """
    moves, _ = row_reduce(site_symmetry(xtal, position).mean(axis=0).T)
    # the coordinate along each direction is a dot product, which needs
    # directions at right angles
    for k in range(1, len(moves)):
        for m in range(k):
            moves[k] -= moves[m] * (moves[k] @ moves[m]) / (moves[m] @ moves[m])
    return moves / np.linalg.norm(moves, axis=1, keepdims=True)


def allowed_u(xtal, position):
    """
    Independent anisotropic displacement parameters for the site symmetry.

    Returns a list of (k, matrix): k = 0-5 for U11 U22 U33 U12 U13 U23, and
    the matrix says how all U_ij change with it.  For example, when U22 has
    to be equal to U11 the matrix for U11 has 1 in both places.
    """
    n = np.linalg.norm(xtal.t_mat_cr2or, axis=0)
    index = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    R = site_symmetry(xtal, position)
    rows = []
    for a, b in index:
        u = np.zeros((3, 3))
        u[a, b] = u[b, a] = 1
        mean = np.mean(R @ (u * np.outer(n, n)) @ R.transpose(0, 2, 1), axis=0)
        mean /= np.outer(n, n)
        rows.append([mean[c, d] for c, d in index])
    rows, pivots = row_reduce(rows)
    result = []
    for row, k in zip(rows, pivots):
        u = np.zeros((3, 3))
        for value, (a, b) in zip(row, index):
            u[a, b] = u[b, a] = value
        result.append((k, u))
    return result


def reference_frames(xtal, cell, rc):
    """
    Produces reciprocal lattice vectors and related parameters

    Parameters:
    space_group : str
        Space group name (will be modified in some cases).
    xtal.cell_alpha, xtal.cell_beta, cell_gamma : float
        Lattice angles in radians.
    xtal.cell_a, xtal.cell_b, xtal.cell_c : float
        Lattice lengths in Angstroms.
    rc.incident_beam_direction : ndarray
        Direct lattice vector that defines the beam direction.
    rc.x_direction : ndarray
        Reciprocal lattice vector that defines the x-axis of the diffraction
        pattern.
    rc.normal : ndarray
        Normal direction in the crystal reference frame.
    """

    tiny = 1e-10

    # Direct lattice vectors in an orthogonal reference frame, Angstrom units
    a_vec_o = np.array([xtal.cell_a, 0.0, 0.0])  # x_o is // to a
    b_vec_o = np.array([xtal.cell_b * np.cos(xtal.cell_gamma),
                        xtal.cell_b * np.sin(xtal.cell_gamma), 0.0])
    c_vec_o = np.array([
        xtal.cell_c * np.cos(xtal.cell_beta),
        xtal.cell_c * (np.cos(xtal.cell_alpha) - np.cos(xtal.cell_beta) *
                       np.cos(xtal.cell_gamma)) / np.sin(xtal.cell_gamma),
        xtal.cell_c * np.sqrt(1.0 - np.cos(xtal.cell_alpha)**2 -
                              np.cos(xtal.cell_beta)**2 -
                              np.cos(xtal.cell_gamma)**2 +
                              2.0 * np.cos(xtal.cell_alpha) *
                              np.cos(xtal.cell_beta) *
                              np.cos(xtal.cell_gamma)) /
        np.sin(xtal.cell_gamma)])

    # Transformation matrix from crystal to orthogonal reference frame
    xtal.t_mat_c2o = np.column_stack((a_vec_o, b_vec_o, c_vec_o))

    # Reciprocal lattice vectors: orthogonal frame in 1/Angstrom units
    ar_vec_o = (2.0*np.pi * np.cross(b_vec_o, c_vec_o) /
                np.dot(b_vec_o, np.cross(c_vec_o, a_vec_o)))
    br_vec_o = (2.0*np.pi * np.cross(c_vec_o, a_vec_o) /
                np.dot(c_vec_o, np.cross(a_vec_o, b_vec_o)))
    cr_vec_o = (2.0*np.pi * np.cross(a_vec_o, b_vec_o) /
                np.dot(a_vec_o, np.cross(b_vec_o, c_vec_o)))
    # not strictly needed but aren't those e-17 things annoying
    ar_vec_o[np.abs(ar_vec_o) < tiny] = 0.0
    br_vec_o[np.abs(br_vec_o) < tiny] = 0.0
    cr_vec_o[np.abs(cr_vec_o) < tiny] = 0.0

    # From crystal to orthogonal for reciprocal vectors
    t_mat_cr2or = np.column_stack((ar_vec_o, br_vec_o, cr_vec_o))

    xtal.t_mat_cr2or = t_mat_cr2or

    # Microscope axes in the orthogonal frame: z along the beam, x along
    # x_direction, which has to be at right angles to it
    z_dir_o = xtal.t_mat_c2o @ rc.incident_beam_direction
    z_dir_o /= np.linalg.norm(z_dir_o)
    x_dir_o = t_mat_cr2or @ rc.x_direction
    x_dir_o /= np.linalg.norm(x_dir_o)
    if abs(x_dir_o @ z_dir_o) > 0.01 and rc.iter_count == 0:
        print("  ***x_direction is not in the zone, using its component in the zone***")
    x_dir_o -= (x_dir_o @ z_dir_o) * z_dir_o
    x_dir_o /= np.linalg.norm(x_dir_o)
    y_dir_o = np.cross(z_dir_o, x_dir_o)

    # Transformation matrix from orthogonal to microscope reference frame
    xtal.t_mat_o2m = np.column_stack((x_dir_o, y_dir_o, z_dir_o)).T

    # Unit normal to the specimen in microscope frame
    xtal.norm_dir_m = xtal.t_mat_o2m @ xtal.t_mat_c2o @ rc.normal
    xtal.norm_dir_m /= np.linalg.norm(xtal.norm_dir_m)

    # Transform from crystal reference frame to microscope frame
    xtal.a_vec_m = xtal.t_mat_o2m @ a_vec_o
    xtal.b_vec_m = xtal.t_mat_o2m @ b_vec_o
    xtal.c_vec_m = xtal.t_mat_o2m @ c_vec_o

    # Reciprocal lattice vectors: microscope frame in 1/Angstrom units
    xtal.ar_vec_m = (2.0*np.pi * np.cross(xtal.b_vec_m, xtal.c_vec_m) /
                 np.dot(xtal.a_vec_m, np.cross(xtal.b_vec_m, xtal.c_vec_m)))
    xtal.br_vec_m = (2.0*np.pi * np.cross(xtal.c_vec_m, xtal.a_vec_m) /
                 np.dot(xtal.b_vec_m, np.cross(xtal.c_vec_m, xtal.a_vec_m)))
    xtal.cr_vec_m = (2.0*np.pi * np.cross(xtal.a_vec_m, xtal.b_vec_m) /
                 np.dot(xtal.c_vec_m, np.cross(xtal.a_vec_m, xtal.b_vec_m)))

    # Output to check
    if rc.debug > 1:
        print(" ")
        np.set_printoptions(precision=5, suppress=True)
        print(f"a = {xtal.cell_a}, b = {xtal.cell_b}, c = {xtal.cell_c}")
        print(f"alpha = {xtal.cell_alpha*180.0/np.pi:.2f}, beta = {xtal.cell_beta*180.0/np.pi:.2f}, gamma = {xtal.cell_gamma*180.0/np.pi:.2f}")
        print(f"X = {rc.x_direction} (reciprocal space)")
        print(f"Z = {rc.incident_beam_direction} (direct space)")
        print(" ")
        print("Transformation crystal to orthogonal (O) frame:")
        print(xtal.t_mat_c2o)
        print(t_mat_cr2or)
        print("O frame:")
        print(f" a = {a_vec_o}")
        print(f" b = {b_vec_o}")
        print(f" c = {c_vec_o}")
        print(f" a* = {ar_vec_o}")
        print(f" b* = {br_vec_o}")
        print(f" c* = {cr_vec_o}")
        print(" ")
        print(f" X = {x_dir_o}")
        print(f" Y = {y_dir_o}")
        print(f" Z = {z_dir_o}")
        print(" ")
        print("Transformation orthogonal to microscope frame:")
        print(xtal.t_mat_o2m)
        print("Microscope frame:")
        print(f" a = {xtal.a_vec_m}")
        print(f" b = {xtal.b_vec_m}")
        print(f" c = {xtal.c_vec_m}")
        print(f" a* = {xtal.ar_vec_m}")
        print(f" b* = {xtal.br_vec_m}")
        print(f" c* = {xtal.cr_vec_m}")
        print(f"Specimen surface normal = {xtal.norm_dir_m}")



def update_coordinates(xtal, cell):
    # put the crystal in the micrcoscope reference frame, in Å
    cell.atom_coordinate = (cell.atom_position[:, 0, np.newaxis]*xtal.a_vec_m +
                            cell.atom_position[:, 1, np.newaxis]*xtal.b_vec_m +
                            cell.atom_position[:, 2, np.newaxis]*xtal.c_vec_m)
    # U_ij refers to reciprocal lattice vectors of unit length; this gives the
    # mean square displacement along x, y, z of the microscope in A^2
    vec = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    vec = vec * np.linalg.norm(xtal.t_mat_cr2or, axis=0) / (2*np.pi)
    cell.u_aniso_m = vec @ cell.u_aniso @ vec.T


def hkl_make(xtal, hkl, bloch, rc):
    """
    Makes the beam pool: reflections allowed by the lattice centring that are
    close to the Bragg condition, in order of |g|.

    The pool is chosen once.  Later calls (when the lattice parameters or the
    voltage change) keep the same reflections and only update the g-vectors,
    otherwise the figure of merit would jump when a beam comes or goes.
    """
    basis_g = np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    if bloch.hkl_indices is not None:
        bloch.g_pool = bloch.hkl_indices @ basis_g
        bloch.g_pool_mag = np.linalg.norm(bloch.g_pool, axis=1) + 1.0e-12
        return

    ar_mag, br_mag, cr_mag = np.linalg.norm(basis_g, axis=1)
    # Determine shell size (smallest basis vector)
    shell = min(ar_mag, br_mag, cr_mag)

    # g_limit > 0 sets the size of the pool, otherwise min_reflection_pool
    if rc.g_limit < 1e-10:
        g_lim = 10.0 * 2 * np.pi
        n_pool = rc.min_reflection_pool
    else:
        g_lim = rc.g_limit * 1.0
        n_pool = np.inf

    # Generate grid of h, k, l values
    max_h, max_k, max_l = (int(np.ceil(g_lim / m))
                           for m in (ar_mag, br_mag, cr_mag))
    hkl_pool = np.stack(np.meshgrid(np.arange(-max_h, max_h + 1),
                                    np.arange(-max_k, max_k + 1),
                                    np.arange(-max_l, max_l + 1),
                                    indexing='ij'), axis=-1).reshape(-1, 3)
    # Lattice centring: the operations without rotation are the lattice
    # translations t, and only reflections with integer h.t are allowed
    pure = np.all(np.abs(xtal.symmetry_matrix - np.eye(3)) < 1e-6, axis=(1, 2))
    phase = hkl_pool @ xtal.symmetry_vector[pure].T
    hkl_pool = hkl_pool[np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1)]

    # Calculate g-vectors and their magnitudes
    g_pool = hkl_pool @ basis_g
    g_mag = np.linalg.norm(g_pool, axis=1) + 1.0e-12
    sorter = np.argsort(np.round(g_mag, 6), kind='stable')
    g_pool = g_pool[sorter]
    hkl_pool = hkl_pool[sorter]
    g_mag = np.linalg.norm(g_pool, axis=1) + 1.0e-12

    # Calculate deviation from Bragg condition
    g_plus_k = g_pool + bloch.big_k
    deviations = np.abs(bloch.big_k_mag -
                        np.linalg.norm(g_plus_k, axis=1)) / g_mag
    deviations[0] = 0  # 000 beam

    # we choose reflections by increasing the radius of reciprocal space
    # explored until we have enough
    # (limited by rc.g_limit or min_reflection_pool, whichever is smallest)

    # first shell
    lnd = 1.0  # Number of the shell
    current_g_limit = shell*lnd
    mask = (g_mag <= current_g_limit) & (deviations < 0.08)
    hkl_indices = hkl_pool[mask]
    # expand until we have enough
    while (len(hkl_indices) < n_pool) and (lnd*shell < g_lim):
        lnd += 1.0
        current_g_limit = shell*lnd
        mask = (g_mag <= current_g_limit) & (deviations < 0.08)
        hkl_indices = hkl_pool[mask]

    # Check if enough beams are present
    if len(hkl_indices) < rc.min_strong_beams:
        raise ValueError("Beam pool is too small, please increase g_limit!")

    # Check if required output HKLs are in the hkl list
    hkl_output = [0]
    for g in hkl.input_hkls:
        idx = np.flatnonzero(np.all(hkl_indices == g, axis=1))
        if len(idx) == 0:
            print(f"  ***{hkl_string(g)} is not in the beam pool, no pattern calculated***")
        else:
            hkl_output.append(int(idx[0]))

    bloch.g_pool = g_pool[mask]
    bloch.g_pool_mag = g_mag[mask]
    bloch.hkl_indices = hkl_indices
    bloch.hkl_output = np.array(hkl_output)
    bloch.n_hkl = len(bloch.g_pool)
    bloch.n_out = len(hkl_output)


def Fg_matrix(xtal, basis, cell, bloch, rc):
    """
    Makes the matrix of structure factors U[g-h] for all pairs of beams in
    the pool, bloch.ug_matrix, size [n_hkl, n_hkl].

    The same g-h occurs many times, so each different one is calculated once.
    Absorption uses the equivalent isotropic B of each atom, as the tables do.
    """
    n = bloch.n_hkl
    index = bloch.hkl_indices.astype(np.int64)
    diff = (index[:, None, :] - index[None, :, :]).reshape(-1, 3)
    span = 2 * np.abs(diff).max() + 1
    code = ((diff[:, 0] * span) + diff[:, 1]) * span + diff[:, 2]
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    diff = diff[first]
    g = diff @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    g_mag, back = np.unique(np.round(np.linalg.norm(g, axis=1), 6),
                            return_inverse=True)

    total = np.zeros(len(g), dtype=np.complex128)
    for i in range(basis.n_atoms):
        f_g = scattering_factor(xtal, basis, rc, g_mag, i).astype(complex)
        if rc.absorption_method == 1:  # proportional model
            f_g *= 1 + 0.01j * rc.absorption_per
        elif rc.absorption_method == 2:  # Bird & King, Thomas
            members = cell.basis_atom_index == i
            u_eq = np.trace(cell.u_aniso_m[members][0]) / 3
            f_g = f_g + 1j * f_thomas(g_mag, 8 * np.pi**2 * u_eq,
                                      basis.atomic_number[i],
                                      bloch.electron_velocity)
        # The Structure Factor Equation
        site = np.zeros(len(g), dtype=np.complex128)
        for k in np.flatnonzero(cell.basis_atom_index == i):
            debye_waller = np.einsum('ij,jk,ik->i', g, cell.u_aniso_m[k], g)
            site += np.exp(-1j * (g @ cell.atom_coordinate[k])
                           - debye_waller / 2)
        total += f_g[back] * site * basis.occupancy[i]

    # Conversion factor from F_g to U_g
    total *= bloch.relativistic_correction / (np.pi * xtal.cell_volume)
    bloch.ug_matrix = total[inverse.ravel()].reshape(n, n)
    # dot products with the surface normal
    bloch.g_dot_norm = bloch.g_pool @ xtal.norm_dir_m
    if rc.debug > 0:
        np.set_printoptions(precision=5, suppress=True)
        print("100 x Ug matrix")
        print(100*bloch.ug_matrix[:5, :5])


def deviation_parameter(bloch, rc, n_pix):
    """
    Deviation parameters (K^2 - |K+g|^2)/2K for all pixels of a pattern of
    n_pix x n_pix, bloch.s_g, size [n_pix, n_pix, n_hkl], and the wave vector
    of each pixel.  The convergence angle is half the width of the pattern
    whatever the number of pixels.
    """
    edge = 2.0*np.pi * rc.convergence_angle
    pix = (np.arange(n_pix) + 0.5) * 2 * edge / n_pix - edge
    k_x, k_y = np.meshgrid(pix, pix)
    k_z = np.sqrt(bloch.big_k_mag**2 - k_x**2 - k_y**2)
    bloch.tilted_k = np.stack([k_x, k_y, k_z], axis=-1)
    bloch.s_g = -(bloch.tilted_k @ bloch.g_pool.T
                  + bloch.g_pool_mag**2 / 2) / bloch.big_k_mag
    bloch.s_g[..., 0] = 0.0


def scattering_factor(xtal, basis, rc, g_mag, i):
    """electron scattering factor of basis atom i for a 1D array of |g|"""
    z = basis.atomic_number[i]
    if rc.scatter_factor_method in (4, 5):
        return f_kappa(xtal, basis, rc, g_mag, i)
    table = {0: f_kirkland, 1: f_lobato, 2: f_peng, 3: f_doyle_turner}
    if rc.scatter_factor_method not in table:
        raise ValueError("No scattering factors chosen in felix.inp")
    f_g = table[rc.scatter_factor_method](z, g_mag).ravel()
    if not np.any(f_g):
        raise ValueError(f"No scattering factor for atomic number {z} in this "
                         "table, please use another scatter_factor_method")
    return f_g


def f_kirkland(z, g_pool_mag):
    """
    calculates atomic scattering factor using the Kirkland model.
    From Appendix C of "Advanced Computing in Electron Microscopy", 2nd ed.

    Parameters:
    bloch.g_pool_mag (ndarray): Magnitude of the scattering vector in 1/Å.
    (NB exp(-i*g.r), physics negative convention)
    z (int): Atomic number, used to index scattering factors.
    kirkland (np.ndarray): Array of scattering factors from pylix_dicts

    Returns:
    ndarray: The calculated Kirkland scattering factor.
    """
    q = g_pool_mag / (2*np.pi)
    # coefficients in shape (3, 1, 1) for broadcasting
    a = fu.kirkland[z-1, 0:6:2].reshape(-1, 1, 1)
    b = fu.kirkland[z-1, 1:7:2].reshape(-1, 1, 1)
    c = fu.kirkland[z-1, 6:11:2].reshape(-1, 1, 1)
    d = fu.kirkland[z-1, 7:12:2].reshape(-1, 1, 1)

    f_g = np.sum(a/(q**2+b), axis=0) + np.sum(c*np.exp(-(d*q**2)), axis=0)
    return f_g


def f_doyle_turner(z, g_pool_mag):
    """
    calculates atomic scattering factor using the Doyle & Turner model.

    Parameters:
    bloch.g_pool_mag (ndarray): Magnitude of the scattering vector in 1/Å.
    (NB exp(-i*g.r), physics negative convention)
    z (int): Atomic number, used to index scattering factors.
    kirkland (np.ndarray): Array of scattering factors from pylix_dicts

    Returns:
    ndarray: The calculated Doyle & Turner scattering factor.
    """
    # Convert g to s
    s = g_pool_mag / (4*np.pi)

    a = fu.doyle_turner[z-1, 0:8:2].reshape(-1, 1, 1)
    b = fu.doyle_turner[z-1, 1:8:2].reshape(-1, 1, 1)

    f_g = np.sum(a * np.exp(-(b * s**2)), axis=0)

    return f_g


def f_lobato(z, g_pool_mag):
    """
    calculates atomic scattering factor using the Lobato model.
    Lobato & van Dyck Acta Cryst A70, 636 (2014)
    Parameters:
    bloch.g_pool_mag (ndarray): Magnitude of the scattering vector in 1/Å.
    (NB exp(-i*g.r), physics negative convention)
    z (int): Atomic number, used to index scattering factors.
    lobato (np.ndarray): Array of scattering factors from pylix_dicts

    Returns:
    ndarray: The calculated Lobato scattering factor.
    """
    # Convert physics to crystallography convention
    g = g_pool_mag / (2*np.pi)

    a = fu.lobato[z-1, 0:5].reshape(-1, 1, 1)
    b = fu.lobato[z-1, 5:10].reshape(-1, 1, 1)
    bg2 = b*(g*g)
    f_g = np.sum(a*(2+bg2)/((1+bg2)**2), axis=0)

    return f_g


def f_peng(z, g_pool_mag):
    """
    calculates atomic scattering factor using the Peng model.
    Peng, Micron 30, 625 (1999)
    Parameters:
    g_pool_mag (ndarray): Magnitude of the scattering vector in 1/Å.
    (NB exp(-i*g.r), physics negative convention)
    z (int): Atomic number, used to index scattering factors.
    peng (np.ndarray): Array of scattering factors from pylix_dicts

    Returns:
    ndarray: The calculated Peng scattering factor.
    """
    # Convert g to s
    s = g_pool_mag / (4*np.pi)

    a = fu.peng[z-1, 0:4].reshape(-1, 1, 1)
    b = fu.peng[z-1, 4:8].reshape(-1, 1, 1)
    b_ = -b*(s**2)
    f_g = np.sum(a*np.exp(b_), axis=0)

    return f_g


def electron_configuration(Z):
    occ = {}
    remaining = Z

    for orb in fu.orbital_order:
        if remaining <= 0:
            break
        cap = fu.orbital_capacity[orb[-1]]
        n = min(cap, remaining)
        occ[orb] = n
        remaining -= n
    exceptions = {
        24: ('3d', '4s', 5, 1),   # Cr: 3d5 4s1
        29: ('3d', '4s', 10, 1),  # Cu: 3d10 4s1
        41: ('4d', '5s', 4, 1),   # Nb
        42: ('4d', '5s', 5, 1),   # Mo
        44: ('4d', '5s', 7, 1),   # Ru
        45: ('4d', '5s', 8, 1),   # Rh
        46: ('4d', '5s', 10, 0),  # Pd
        47: ('4d', '5s', 10, 1),  # Ag
        78: ('5d', '6s', 9, 1),   # Pt
        79: ('5d', '6s', 10, 1),  # Au
    }

    if Z in exceptions:
        d, s, d_occ, s_occ = exceptions[Z]
        occ[d] = d_occ
        occ[s] = s_occ

    return occ


def core_valence(occ, Z):
    # only include occupied orbitals
    orbitals = [o for o in occ if occ[o] > 0]
    max_n = max(int(o[0]) for o in orbitals)

    # Main group
    if Z <= 20 or 31 <= Z <= 36 or Z == 46 or 49 <= Z <= 54 or Z >= 81:
        valence = [o for o in orbitals if int(o[0]) == max_n]
    else:
        # Transition / f-block
        valence = [
            o for o in orbitals
            if int(o[0]) == max_n or
            (int(o[0]) == max_n - 1 and o[1] in ['d', 'f'])]

    core = [o for o in orbitals if o not in valence]

    return core, valence


def orb(Z):
    # gives lists of orbitals, core and valence, pc and pv
    occ = electron_configuration(Z)
    core, valence = core_valence(occ, Z)
    pc = sum(occ[o] for o in core)
    pv = sum(occ[o] for o in valence)
    orb = {
        'orbitals': list(occ.keys()),
        'core_orbitals': core,
        'valence_orbitals': valence,
        'occupation': occ,
        'pc': pc,
        'pv': pv
    }
    return orb


def slater(Z, orbital, method):
    """
    Coefficients of an orbital as a sum of Slater-type functions
    C * N * r^(n-1) * exp(-zeta*r), with r in Bohr radii.
    method 4: Coppens et al., https://harker.chem.buffalo.edu/group/wavtable.html
    method 5: Bunge et al., Atomic Data and Nuclear Data Tables 53, 113 (1993)
    returns C*N, zeta, n
    """
    table = fu.coppens_coefficients if method == 4 else fu.bunge_coefficients
    if Z not in table:
        raise ValueError(f"No orbitals for atomic number {Z}")
    data = table[Z][orbital]
    zeta = np.asarray(data['Z_jl'], dtype=float)
    n = np.asarray(data['n'], dtype=float)
    norm = (2*zeta)**(n + 0.5) / np.sqrt(np.exp(gammaln(2*n + 1)))
    return np.asarray(data['C_jln'], dtype=float) * norm, zeta, n


def shell_density(Z, orbitals, occupation, method, r):
    """radial electron density of a set of orbitals; r in Bohr radii"""
    rho = np.zeros_like(r)
    for orbital in orbitals:
        c_n, zeta, n = slater(Z, orbital, method)
        R_nl = np.sum(c_n * r[:, None]**(n - 1) * np.exp(-zeta*r[:, None]), axis=1)
        rho += occupation[orbital] * R_nl**2
    return rho


def shell_factor(Z, orbitals, occupation, method, q):
    """X-ray scattering factor of a set of orbitals; q in 1/Bohr radius"""
    f_x = np.zeros_like(q)
    q3 = np.maximum(q, 1e-6)[:, None, None]
    for orbital in orbitals:
        c_n, zeta, n = slater(Z, orbital, method)
        zz = zeta[:, None] + zeta[None, :]
        nn = n[:, None] + n[None, :]
        f_x += occupation[orbital] * np.sum(
            c_n[:, None] * c_n[None, :] * np.exp(gammaln(nn))
            * np.sin(nn * np.arctan2(q3, zz))
            / (q3 * (zz**2 + q3**2)**(nn / 2)), axis=(1, 2))
    return f_x


def electron_density(xtal, basis, rc):
    """
    Sets up the core and valence populations pc and pv, and the radial
    electron densities of both for plotting (electrons per A^3, r in A).
    """
    basis.core = np.zeros([basis.n_atoms, xtal.n_points], dtype=float)
    basis.valence = np.zeros([basis.n_atoms, xtal.n_points], dtype=float)
    r = np.linspace(1e-6, xtal.r_max, xtal.n_points)
    r_b = r / xtal.bohr_radius

    for i in range(basis.n_atoms):
        Z = basis.atomic_number[i]
        kappa = basis.kappa[i]
        orbi = orb(Z)
        if rc.iter_count == 0:
            basis.pc[i] = orbi["pc"]
            # NB zero pv in the cif means 'calculate the default'
            if basis.pv[i] == 0:
                basis.pv[i] = orbi["pv"]
        basis.n_electrons[i] = basis.pc[i] + basis.pv[i]

        # NB for valence electrons we use r*kappa rather than r
        # see 'Coppens X-ray charge density and chemical bonding', Eq. 3.18
        occ, method = orbi['occupation'], rc.scatter_factor_method
        core = shell_density(Z, orbi['core_orbitals'], occ, method, r_b)
        valence = shell_density(Z, orbi['valence_orbitals'], occ, method,
                                kappa * r_b)
        for density, shell, n_e in ((core, basis.core, basis.pc[i]),
                                    (valence, basis.valence, basis.pv[i])):
            integral = np.trapezoid(density * r**2, r)
            if integral > 0:
                shell[i] = n_e * density / integral
        if rc.plot > 2:
            sim.plot_charge_density(xtal, basis, rc, i)


def f_kappa(xtal, basis, rc, g_pool_mag, i):
    """
    Electron scattering factor in the kappa formalism: the X-ray scattering
    factors of core and valence shells (analytical integrals of the
    Slater-type functions), converted with the Mott-Bethe formula.

    g_pool_mag : 1D array of g magnitudes (including 2 pi), 1/A
    i : index of the atom in the basis
    """
    Z = basis.atomic_number[i]
    orbi = orb(Z)
    occ, method = orbi['occupation'], rc.scatter_factor_method
    # the orbitals are in units of the Bohr radius
    q = g_pool_mag * xtal.bohr_radius
    f_core = shell_factor(Z, orbi['core_orbitals'], occ, method, q)
    # expansion of the valence shell by kappa changes the scale of q
    f_valence = shell_factor(Z, orbi['valence_orbitals'], occ, method,
                             q / basis.kappa[i])
    f_valence *= basis.pv[i] / orbi["pv"]

    # Mott-Bethe, with sin(theta)/lambda = g/(4 pi).  g=0 is infinite for a
    # charged atom, it is not used in the calculation
    f_k = f_kirkland(Z, g_pool_mag).ravel()
    far = g_pool_mag > 1e-6
    f_e = np.array(f_k)
    f_e[far] = 16 * np.pi**2 * xtal.mott * \
        (Z - f_core[far] - f_valence[far]) / g_pool_mag[far]**2

    if rc.plot > 2:
        s = g_pool_mag / (4 * np.pi)
        sim.plot_f_x(s, f_valence, f_core, basis.kappa[i], basis.pv[i],
                     basis.atom_label[i])
        sim.plot_f_e(basis, rc, s, f_e, f_k, i)
    return f_e


def four_gauss(s, a):
    """
    sum of four Gaussians & a constant for Thomas f_prime
    s : float, sin(theta)/lambda, can be an array [n_hkl, n_hkl]
    a : array of floats size [9] from Thomas look up table
    Returns : f_prime, array [n_hkl, n_hkl], the imaginary part of the
    scattering factor
    """
    f = (a[..., 0] * np.exp(-np.abs(a[..., 1]) * s**2) +
         a[..., 2] * np.exp(-np.abs(a[..., 3]) * s**2) +
         a[..., 4] * np.exp(-np.abs(a[..., 5]) * s**2) +
         a[..., 6] * np.exp(-np.abs(a[..., 7]) * s**2) +
         a[..., 8])
    return f


def f_thomas(g, B, Z, v):
    """
    Absorptive scattering factors f'(s, B) of Bird & King, from the table of
    Thomas, interpolated in B and scaled to electron velocity v.

    g : 1D array of g magnitudes (including 2 pi), 1/A
    B : isotropic B, A^2;  Z : atomic number;  v : electron velocity, m/s
    """
    s = g / (4 * np.pi)  # sin(theta)/lambda
    B_table = np.array([0., 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
                        0.7, 1, 1.5, 2, 2.75, 4])
    if Z < 1 or Z > 103:
        raise ValueError("Absorptive f: invalid Z")
    B = min(max(B, 0.), 4.)
    # f' is zero without thermal vibration
    values = np.vstack([np.zeros_like(s)]
                       + [four_gauss(s, row) for row in fu.thomas[Z - 1]])
    hi = max(np.searchsorted(B_table, B), 1)
    w = (B - B_table[hi-1]) / (B_table[hi] - B_table[hi-1])
    f_p = (1 - w) * values[hi-1] + w * values[hi]
    return np.maximum(f_p, 0) * c / v


def read_mask(cbed, bloch, rc):
    """
    loads images in the Masks folder into cbed.lacbed_mask_i (files 0_) and
    cbed.lacbed_mask_j (files 1_), size [n_correlations, d, d, n_out]
    """
    folder = os.path.join(rc.path, 'Masks')
    if not os.path.isdir(folder):
        raise ValueError('No Masks folder found, run a correlation analysis (X)')
    d = 2*rc.image_radius
    n = max(rc.n_variables * (rc.n_variables - 1) // 2, 1)
    masks = np.zeros((2, n, d, d, bloch.n_out))
    for i, g in enumerate(bloch.hkl_indices[bloch.hkl_output]):
        for j in range(n):
            for k in range(2):
                fname = os.path.join(folder, f"{k}_{j}_{hkl_string(g)}.bin")
                masks[k, j, :, :, i] = np.fromfile(
                    fname, dtype=np.float64).reshape(d, d)
    cbed.lacbed_mask_i, cbed.lacbed_mask_j = masks


def read_dm3(file_path, x, debug):
    """
    Reads a .dm3 file, finds tags (ignores their structure and content),
    and extracts image data.

    We assume a square image of size[x, x]

    In principle it is possible to get the dimensions of the image from the
    tags and use this to determine image size x.  However if the image
    size doesn't match the simulation there's not much point (at the moment)

    We look for delimiters %%%% that lies between tag labels and data
    """
    if debug > 3:
        print(f"Reading image {file_path}")
    y = x
    try:
        with open(file_path, 'rb') as f:
            n_tags = 0
            n_datatags = 0
            tag_delimiter = b'%%%%'
            tag_label = ""
            # Initialize an empty image
            image = np.zeros((y, x), dtype=np.float32)

            # Create a buffer for 60 bytes
            buffersize = 60
            prev_bytes = bytearray(buffersize)
            prev_4_bytes = bytearray(4)

            # first go through the tags
            find_tags = True
            while find_tags is True:
                # Read one byte at a time
                byte = f.read(1)
                if not byte:
                    # End of file
                    raise ValueError("Unexpected end of file")
                    break
                prev_bytes = prev_bytes[1:] + byte
                prev_4_bytes = prev_4_bytes[1:] + byte

                if prev_4_bytes == tag_delimiter:
                    n_tags += 1
                    tag_label = ""
                    # The tag label is in the bytes before delimiter
                    for j in range(buffersize-5, 0, -1):
                        char_byte = prev_bytes[j]
                        if chr(char_byte) == '%':  # previous tag
                            break
                        if 32 <= char_byte <= 126:  # ASCII character
                            tag_label = chr(char_byte) + tag_label
                        else:
                            break

                    # 16 bytes of tag information
                    # first 4 bytes = tag type
                    tag_type = struct.unpack('>I', f.read(4))[0]
                    if tag_type == 1:
                        data_type = "int"
                    elif tag_type == 2:
                        data_type = "int16"
                    elif tag_type == 3:
                        data_type = "real 4"
                    elif tag_type == 4:
                        data_type = "uint16"
                    elif tag_type == 5:
                        data_type = "uint32"
                    elif tag_type == 6:
                        data_type = "float32"
                    elif tag_type == 7:
                        data_type = "float64"
                    elif tag_type == 8:
                        data_type = "bool"
                    elif tag_type == 9:
                        data_type = "uint8 character"
                    elif tag_type == 10:
                        data_type = "octet"
                    elif tag_type == 11:
                        data_type = "uint64"
                    else:
                        data_type = str(tag_type)
                        # raise ValueError("Data type not recognised")

                    # next 4 bytes is the tag form (not sure about these)
                    data_form = ""
                    tag_form = struct.unpack('>I', f.read(4))[0]
                    if tag_form == 15:
                        data_form = "1D array"
                    elif tag_form == 5:
                        data_form = "int"
                    elif tag_form == 6:
                        data_form = "float"
                    elif tag_form == 8:
                        data_form = "bool"
                    elif tag_form == 20:
                        data_form = "2D array"
                    if debug > 3:
                        print(f"{tag_label}: {data_type}, {data_form}")

                    # Check if it's the second 'Data' tag
                    if tag_label == 'Data':
                        n_datatags += 1
                        if n_datatags == 2:  # found it
                            find_tags = False

            # Read the image
            # next 4 bytes is data_type (again?_
            tag_type = struct.unpack('>I', f.read(4))[0]
            if tag_type == 2:
                pix_bytes = 2  # Signed 2-byte integer
            elif tag_type == 3:
                pix_bytes = 4  # Signed 4-byte integer
            elif tag_type == 4:
                pix_bytes = 2  # Unsigned 2-byte integer
            elif tag_type == 5:
                pix_bytes = 4  # Unsigned 4-byte integer
            elif tag_type == 6:
                pix_bytes = 4  # int32
            elif tag_type == 7:
                pix_bytes = 8  # int64
            elif tag_type == 9:
                pix_bytes = 1  # Signed 1-byte integer
            elif tag_type == 10:
                pix_bytes = 1  # Unsigned 1-byte integer
            else:
                raise ValueError(f"data type [{tag_type}] not recognised")

            # final 4 bytes is data length
            data_length = struct.unpack('>I', f.read(4))[0]
            # Check data array length, error if things don't match
            expected_data_length = y * x
            if data_length != expected_data_length:
                raise ValueError(f"Data length mismatch. Expected: {expected_data_length}, Got: {data_length}")

            total_bytes = data_length * pix_bytes  # 4 bytes per float32
            raw_data = f.read(total_bytes)
            # Error if things don't match
            if len(raw_data) != total_bytes:
                raise ValueError(f"Error: Incomplete data read. Expected {total_bytes} bytes, got {len(raw_data)} bytes.")

            # put the data into a 2D image according to its data type
            if tag_type == 2:
                image = np.frombuffer(raw_data, dtype='<i2').reshape((x, y))
            if tag_type == 3:
                image = np.frombuffer(raw_data, dtype='<i4').reshape((x, y))
            if tag_type == 4:
                image = np.frombuffer(raw_data, dtype='<u2').reshape((x, y))
            if tag_type == 5:
                image = np.frombuffer(raw_data, dtype='<u4').reshape((x, y))
            if tag_type == 6:
                image = np.frombuffer(raw_data, dtype='<f4').reshape((x, y))
            if tag_type == 7:
                image = np.frombuffer(raw_data, dtype='<f8').reshape((x, y))
            if tag_type == 9:
                image = np.frombuffer(raw_data, dtype=np.int8).reshape((x, y))
            if tag_type == 10:
                image = np.frombuffer(raw_data, dtype=np.uint8).reshape((x, y))
        return image

    except FileNotFoundError:
        print(f"{file_path} not found")


def get_git():
    # Search PATH first (works on Linux, macOS, and Windows when PATH is correct)
    git_exe = shutil.which('git')

    # If not on PATH, try common install locations per platform
    if git_exe is None:
        if sys.platform == 'win32':
            candidates = [
                r'C:\Program Files\Git\cmd\git.exe',
                r'C:\Program Files (x86)\Git\cmd\git.exe',
                os.path.expandvars(r'%LOCALAPPDATA%\Programs\Git\cmd\git.exe'),
            ]
            # the copy that comes with GitHub Desktop
            candidates += sorted(glob.glob(os.path.expandvars(
                r'%LOCALAPPDATA%\GitHubDesktop\app-*\resources\app\git'
                r'\cmd\git.exe')), reverse=True)
        elif sys.platform == 'darwin':
            candidates = [
                '/usr/bin/git',
                '/usr/local/bin/git',
                '/opt/homebrew/bin/git',  # Apple Silicon Homebrew
            ]
        else:  # Linux and other Unix
            candidates = [
                '/usr/bin/git',
                '/usr/local/bin/git',
            ]
        git_exe = next((p for p in candidates if os.path.isfile(p)), None)

    if git_exe is None:
        return 'unknown'

    try:
        repo_dir = os.path.dirname(os.path.abspath(__file__))
        commit_id = subprocess.check_output(
            [git_exe, 'rev-parse', 'HEAD'],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL
        ).strip().decode('utf-8')
    except Exception:
        commit_id = 'unknown'
    return commit_id


def hkl_string(hkl):
    """indices as in the file names, e.g. +1-1+0"""
    return "".join(f"{x:+d}" for x in hkl)
