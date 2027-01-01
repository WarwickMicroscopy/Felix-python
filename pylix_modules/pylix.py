import ast
import fractions
import functools
import glob
import re
import numpy as np
from scipy.constants import angstrom, atomic_mass, c, e, h, m_e
from scipy.special import gammaln
from CifFile import CifFile
import struct
from pylix_modules import simulate as sim  # simulation control and output
from pylix_modules import pylix_dicts as fu
from pylix_modules import potential as pot
import os
import sys
import shutil
import subprocess
import textwrap
import time
import zipfile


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
                # a setting starts with its name and =, the rest is text
                if not re.match(r'\w+\s*=', line):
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
        "_felix_valence_pv",
        "_felix_valence_kappa",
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
        "_space_group_name_hall",
        "_space_group_name_h-m_full",
        "_atom_site_symmetry_multiplicity",
        "_atom_site_site_symmetry_multiplicity",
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

    # names that are not in the CIF dictionary have a prefix in new files
    for name in ("pv", "kappa"):
        if "felix_valence_" + name in cif_dict:
            cif_dict["atom_site_" + name] = cif_dict.pop("felix_valence_" + name)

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


def operation(matrix, vector=(0, 0, 0)):
    """symmetry operation as a 4x4 matrix"""
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = matrix, vector
    return result


def close_group(operations):
    """
    All the operations that can be made by combining the given ones, without
    lattice translations [n, 4, 4].  Translations must be multiples of 1/48.
    """
    def tidy(ops):
        ops = np.array(ops).reshape(-1, 4, 4)
        ops[:, :3, 3] = np.round(ops[:, :3, 3] * 48) % 48 / 48
        _, first = np.unique(np.round(ops[:, :3].reshape(len(ops), -1) * 48),
                             axis=0, return_index=True)
        return ops[np.sort(first)]

    group = tidy([np.eye(4), *operations])
    while True:
        larger = tidy(np.concatenate(
            [group, np.einsum('iab,jbc->ijac', group, group).reshape(-1, 4, 4)]))
        if len(larger) == len(group):
            return group
        if len(larger) > 192:
            raise ValueError("The symmetry operations are not a space group")
        group = larger


def same_group(first, second):
    """True if two sets of operations are the same"""
    a, b = ({tuple(np.round(op[:3].ravel() * 48).astype(int)) for op in group}
            for group in (first, second))
    return a == b


def change_axes(group, axes):
    """
    A space group with other unit cell axes, given by the columns of axes in
    terms of the old ones.  The origin stays where it is.
    """
    new = operation(np.linalg.inv(axes))
    old_cell = [operation(np.eye(3), new[:3, k]) for k in range(3)]
    return close_group([*(new @ group @ operation(axes)), *old_cell])


def hall_operations(symbol):
    """
    The operations for a Hall symbol (S.R. Hall, Acta Cryst. A37, 517, 1981),
    which defines the setting and the origin as well as the space group.
    """
    symbol = symbol.replace('_', ' ').replace('=', '"')
    shift = re.search(r"\((.*)\)", symbol)
    symbol = re.sub(r"\(.*\)", "", symbol)
    lattice, *parts = symbol.split()
    h = 0.5
    centring = {'P': [], 'A': [[0, h, h]], 'B': [[h, 0, h]], 'C': [[h, h, 0]],
                'I': [[h, h, h]], 'F': [[0, h, h], [h, 0, h]],
                'R': [[2/3, 1/3, 1/3]], 'H': [[2/3, 1/3, 0]]}
    translations = {'a': [h, 0, 0], 'b': [0, h, 0], 'c': [0, 0, h],
                    'n': [h, h, h], 'u': [h/2, 0, 0], 'v': [0, h/2, 0],
                    'w': [0, 0, h/2], 'd': [h/2, h/2, h/2]}
    # rotations around z
    rotations = {1: np.eye(3), 2: np.diag([-1, -1, 1]),
                 3: np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]]),
                 4: np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
                 6: np.array([[1, -1, 0], [1, 0, 0], [0, 0, 1]])}

    ops = [operation(np.eye(3), v) for v in centring[lattice[-1].upper()]]
    if lattice[0] == '-':
        ops.append(operation(-np.eye(3)))
    axis, before = 2, 0  # axis and order of the previous rotation
    for i, part in enumerate(parts):
        sign, part = (-1 if part[0] == '-' else 1), part.lstrip('-')
        n = int(part[0])
        letters = part[1:]
        direction = next((x for x in letters if x in "xyz'\"*"), None)
        # directions that are left out: z; then x after 2 or 4 and a-b after
        # 3 or 6; then the body diagonal
        if direction is None:
            if i == 1 and n == 2:
                direction = 'x' if before in (2, 4) else "'"
            elif i == 2 and n == 3:
                direction = '*'
            else:
                direction = 'z'
        if direction == '*':
            matrix = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        elif direction in "'\"":
            s = -1 if direction == "'" else 1
            matrix = np.array([[0, s, 0], [s, 0, 0], [0, 0, -1]])
            matrix = np.roll(matrix, axis - 2, (0, 1))
            if parts[0].lstrip('-').startswith('3*'):
                matrix = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
        else:
            axis = 'xyz'.index(direction)
            matrix = np.roll(rotations[n], axis - 2, (0, 1))
        vector = np.zeros(3)
        for letter in letters:
            if letter.isdigit():  # screw axis
                vector[axis] += int(letter) / n
            elif letter in translations:
                vector += translations[letter]
        ops.append(operation(sign * matrix, vector))
        before = n
    group = close_group(ops)
    if shift:
        if ',' in shift[1]:
            matrix, vector = symop_convert([shift[1]])
            change = operation(matrix[0], vector[0])
        else:
            change = operation(np.eye(3),
                               [float(x) / 12 for x in shift[1].split()])
        moved = change @ group @ np.linalg.inv(change)
        lattice = [operation(np.eye(3), change[:3, k]) for k in range(3)]
        group = close_group([*moved, *lattice])
    return group


@functools.lru_cache(maxsize=1)
def space_group_settings():
    """
    Names of the settings of all space groups: a dictionary, with a list of
    (number, Hall symbol, axes, choice) for each name.  The axes are for
    change_axes; the choice is '1' or '2' for the origin, 'H' or 'R' for
    hexagonal or rhombohedral axes, otherwise ''.

    Different axes:
        monoclinic: unique axis b, c or a and three cell choices
        orthorhombic: six orders of the axes
        tetragonal: C and F cells of twice the volume, when the name is clear
        triclinic: A, B, C, I and F cells
    """
    table = {}

    def add(names, number, axes=np.eye(3)):
        for k, hall in enumerate(halls):
            choice = '' if len(halls) == 1 else \
                ('HR'[k] if 142 < number < 168 else '12'[k])
            for name in names:
                table.setdefault(name, []).append((number, hall, axes, choice))

    a, b, c = np.eye(3)
    for standard, number in fu.space_groups.items():
        halls = fu.hall_symbols[number - 1].split('|')
        names = (standard, *fu.old_space_group_names.get(number, ()))
        if number < 3:
            add(names, number)
            for letter, axes in (('A', (a, b-c, b+c)), ('B', (a+c, b, c-a)),
                                 ('C', (a-b, a+b, c)), ('I', (b+c, a+c, a+b)),
                                 ('F', (b+c-a, a+c-b, a+b-c))):
                add([letter + standard[1:]], number, np.column_stack(axes))
        elif number < 16:
            glide = {'c': c/2}.get(standard[-1])
            n_fold = standard[1:].split('/')[0].rstrip('c')
            order = []
            # cells with unique axis b, then the same with axis c and axis a
            for x, z in ((a, c), (-a-c, a), (c, -a-c), (c, -a), (a, a+c),
                         (-a-c, c)):
                for k, unique in enumerate('bca'):
                    axes = np.roll(np.column_stack((x, b, z)), k, 1)
                    if np.linalg.det(axes) < 0:
                        axes[:, 'abc'.index(unique)] *= -1
                    new = np.linalg.inv(axes)
                    letter = 'P'
                    if standard[0] == 'C':
                        zero = np.abs((new @ (a + b)) % 2) < 0.5
                        letter = 'I' if not zero.any() else \
                            'ABC'[int(np.argmax(zero))]
                    plane = n_fold
                    if glide is not None:
                        half = np.abs((new @ glide * 2) % 2) > 0.5
                        plane = 'n' if half.sum() == 2 else \
                            'abc'[int(np.argmax(half))]
                        if '/' in standard:
                            plane = n_fold + '/' + plane
                    elif '/' in standard:
                        plane = n_fold + '/m'
                    where = 'abc'.index(unique)
                    order.append((k, [letter + plane, letter + '1' * where
                                      + plane + '1' * (2 - where)], axes))
            for _, names, axes in sorted(order, key=lambda x: x[0]):
                add(names, number, axes)
        elif number < 75:
            tokens = [re.findall(r"21|[1-9]|[a-z]", name[1:]) for name in names]
            for axes in ((a, b, c), (b, a, -c), (c, a, b), (-c, b, a),
                         (b, c, a), (a, -c, b)):
                axes = np.column_stack(axes)
                old = np.argmax(np.abs(axes), axis=0)  # old axis for each new
                letters = dict(zip('abcABC', 'abcABC'))
                for new_axis, old_axis in enumerate(old):
                    letters['abc'[old_axis]] = 'abc'[new_axis]
                    letters['ABC'[old_axis]] = 'ABC'[new_axis]
                add({letters.get(name[0], name[0]) + ''.join(
                    letters.get(token[k], token[k]) for k in old)
                    for name, token in zip(names, tokens)}, number, axes)
        else:
            add(names, number)
            tokens = re.findall(r"-[1-6]|(?:21|4[123]|[1-6])(?:/[a-z])?|[a-z]",
                                standard[1:])
            if number < 143 and not set('abnd') & set(standard):
                axes = np.column_stack((a - b, a + b, c))
                letter = {'P': 'C', 'I': 'F'}[standard[0]]
                add([letter + tokens[0] + ''.join(tokens[:0:-1])], number, axes)
    return table


def tidy_symbol(symbol):
    """
    Different ways of writing a Hermann-Mauguin symbol.
    Returns the symbol as used in space_group_settings, and the choice of
    origin or axes ('1', '2', 'H', 'R' or '').
    """
    choice = ''
    found = re.search(r"\(?origin\D*([12])\)?|:\s*([12HRhr])\s*$"
                      r"|(?<=[\w)])\s+\(?([SZHR])\)?\s*$", symbol)
    if found:
        choice = next(x for x in found.groups() if x).upper()
        choice = {'S': '1', 'Z': '2'}.get(choice, choice)  # used by the ICSD
        symbol = symbol[:found.start()]
    symbol = re.sub(r"\s*:.*|sub|[\s_'\"{}$]", "", symbol)
    symbol = re.sub(r"\((\d)\)", r"\1", symbol)  # P2(1)/c
    symbol = re.sub(r"\\(?:bar|overline)", "-", symbol)
    symbol = symbol[:1].upper() + symbol[1:].lower()
    table = space_group_settings()
    if symbol[:1] == 'H':  # Protein Data Bank, rhombohedral lattice
        symbol, choice = 'R' + symbol[1:], 'H'
    if symbol in table:
        return symbol, choice
    # full symbols, such as F 4/m -3 2/m or P 21/n 21/m 21/a
    short = re.sub(r"2[1]?/([a-z])", r"\1", symbol)
    short = re.sub(r"4[1-3]?/([a-z])(?=-?3)", r"\1", short)
    for trial in (short, re.sub(r"^(.[a-z])3", r"\1-3", short),  # Fm3m
                  re.sub(r"(?<=.{3})1$", "", short)):
        if trial in table:
            return trial, choice
    return symbol, choice


def cell_metric(lengths, angles):
    """dot products of the unit cell vectors, angles in radians"""
    cosine = np.eye(3)
    for k, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        cosine[i, j] = cosine[j, i] = np.cos(angles[k])
    return cosine * np.outer(lengths, lengths)


def fits_cell(matrices, metric, tolerance=3e-3):
    """True if the operations do not change the unit cell"""
    size = np.sqrt(np.diag(metric))
    moved = matrices.transpose(0, 2, 1) @ metric @ matrices
    return np.all(np.abs(moved - metric) < tolerance * np.outer(size, size))


def find_symmetry(xtal, symbols, number, hall, symops, positions, multiplicity):
    """
    Finds the space group and its operations: xtal.space_group,
    space_group_number, symmetry_matrix and symmetry_vector.

    symbols      Hermann-Mauguin symbols in the .cif, any setting
    number       space group number, or None
    hall         Hall symbol, or None
    symops       operations in the .cif, or None
    positions    atoms, with their multiplicity (or None), which can show
                 which origin has been used

    The operations in the .cif are used if there are any.  If not, they come
    from the Hall symbol or from the name, when that is not ambiguous.
    """
    metric = cell_metric((xtal.cell_a, xtal.cell_b, xtal.cell_c),
                         (xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma))
    table = space_group_settings()
    name, choice, options = "", "", []
    for symbol in symbols:
        name, choice = tidy_symbol(symbol)
        options = table.get(name, [])
        if options:
            break
    if not options and number:
        standard = list(fu.space_groups)[number - 1]
        if name:
            print(f"  Space group symbol {name} is not known")
        else:
            name = standard
            options = table[name]
    if options and number and all(x[0] != number for x in options):
        print(f"  ***Space group {name} is number {options[0][0]}, but the .cif "
              f"says {number}***")
    if number and any(x[0] == number for x in options):
        options = [x for x in options if x[0] == number]
    elif options:
        number = options[0][0]

    def fits(option):
        return fits_cell(change_axes(hall_operations(option[1]),
                                     option[2])[:, :3, :3], metric)

    group = None
    if symops:
        matrix, vector = symop_convert(symops)
        if not fits_cell(matrix, metric):
            raise ValueError("The symmetry operations in the .cif do not fit "
                             "the unit cell")
        nearest = np.round(vector * 48) / 48
        if np.all(np.abs(vector - nearest) < 2e-3):  # 0.333 becomes 1/3
            group = close_group([operation(m, v)
                                 for m, v in zip(matrix, nearest)])
            unique = np.unique(np.round(np.concatenate(
                [matrix.reshape(-1, 9), nearest % 1], axis=1) * 48) % 2304,
                axis=0)
            if len(group) > len(unique):
                print(f"  The .cif has {len(unique)} symmetry operations, the "
                      f"complete set has {len(group)}")
                matrix, vector = group[:, :3, :3], group[:, :3, 3]
            else:
                vector = nearest
        else:
            print("  Unusual translations, symmetry operations not checked")
    elif hall:
        group = hall_operations(hall)
        if not fits_cell(group[:, :3, :3], metric):
            raise ValueError(f"Hall symbol {hall} does not fit the unit cell")
        matrix, vector = group[:, :3, :3], group[:, :3, 3]
    elif options:
        # axes that fit the cell, then the choice of origin
        options = [x for x in options if fits(x)]
        if not options:
            raise ValueError(f"Space group {name} does not fit the unit cell")
        if choice and any(x[3] == choice for x in options):
            options = [x for x in options if x[3] == choice]
        groups = [change_axes(hall_operations(x[1]), x[2]) for x in options]
        if len({x[3] for x in options}) > 1 and multiplicity is not None:
            good = [k for k, g in enumerate(groups) if np.array_equal(
                [site_multiplicity(g[:, :3, :3], g[:, :3, 3], r)
                 for r in positions], multiplicity)]
            options = [options[k] for k in good] or options
            groups = [groups[k] for k in good] or groups
        if len({x[3] for x in options}) > 1:
            raise ValueError(
                f"Space group {name} has two origins.  Please write {name}:1 or "
                f"{name}:2 (centre of symmetry at 0,0,0) in the .cif, or give "
                "the symmetry operations")
        group = groups[0]
        matrix, vector = group[:, :3, :3], group[:, :3, 3]
        print(f"  Symmetry operations from the space group name, {name}"
              + (f":{options[0][3]}" if options[0][3] else ""))
    else:
        raise ValueError("No symmetry operations or known space group in the .cif")

    if group is not None and (symops or hall):
        # does it agree with the name?
        def matches(options):
            return [x for x in options if same_group(
                group, change_axes(hall_operations(x[1]), x[2]))]
        if not options:
            for name, options in table.items():
                if matches(options):
                    number = options[0][0]
                    print(f"  The symmetry operations are space group {name}")
                    break
            else:
                name, number = name if symbols else "Unknown", number or 0
        elif not matches(options):
            size = {len(hall_operations(x[1])) * round(np.linalg.det(x[2]))
                    for x in options}
            if len(group) in size:
                print(f"  {name} has an unusual setting or origin: using the "
                      "symmetry operations given")
            else:
                print(f"  ***{name} should have {min(size)} symmetry operations "
                      f"but there are {len(group)}, please check the .cif***")
    xtal.space_group, xtal.space_group_number = name, number or 0
    xtal.space_group_symbol = symbols[0] if symbols else name
    xtal.symmetry_matrix, xtal.symmetry_vector = matrix, vector


def site_multiplicity(matrix, vector, position):
    """number of equivalent positions in the unit cell"""
    points = matrix @ position + vector
    diff = points[:, None] - points[None]
    diff -= np.round(diff)
    return int(np.sum(~np.any(np.tril(
        np.all(np.abs(diff) < 1e-3, axis=2), -1), axis=1)))


@functools.lru_cache(maxsize=1)
def wyckoff_table():
    """
    Wyckoff positions from Wyckoff.csv, which is part of spglib (see
    Wyckoff_LICENSE.txt).  A dictionary: for each set of operations, a list
    of (multiplicity, letter, coordinates).

    Ccca and Cccb with origin 1 have the same operations, but e and f are
    swapped (also Abaa/Acaa and Bbcb/Bbab).  The first of each is used.
    """
    settings = []
    path = os.path.join(os.path.dirname(__file__), "Wyckoff.csv")
    with open(path, encoding="utf-8") as file:
        for line in file:
            item = line.strip().split(':')
            if item[0].isdigit():  # a new setting
                sites = []
                settings.append((item[1], sites))
            elif len(item) > 4 and item[2]:
                sites.append((int(item[2]), item[3], item[5:]))
            elif len(item) > 4:  # more coordinates for the same letter
                sites[-1][2].extend(item[1:])

    centring = {'A': [[0, .5, .5]], 'B': [[.5, 0, .5]], 'C': [[.5, .5, 0]],
                'I': [[.5, .5, .5]], 'R': [[2/3, 1/3, 1/3], [1/3, 2/3, 2/3]],
                'F': [[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]}
    table = {}
    for name, sites in settings:
        sites = [(m, letter, [x.strip('()') for x in xyz if x])
                 for m, letter, xyz in sites]
        # the general position, listed first, gives the operations
        matrix, vector = symop_convert(sites[0][2])
        lattice = [[0, 0, 0]]
        if len(matrix) < sites[0][0]:  # not for rhombohedral axes
            lattice += centring[name[0]]
        table.setdefault(operation_set(
            np.tile(matrix, (len(lattice), 1, 1)),
            np.concatenate([vector + shift for shift in lattice])), sites)
    return table


def operation_set(matrix, vector):
    """symmetry operations as a set, to look them up in a dictionary"""
    return frozenset(map(tuple, np.concatenate(
        [np.round(matrix).reshape(-1, 9), np.round(vector * 48) % 48],
        axis=1).astype(int)))


def wyckoff_letters(xtal, positions):
    """
    The Wyckoff letter of each position, or '?' if it is not known.

    The letters depend on the setting and origin.  If the operations are not
    in the table the axes are changed to those of the standard setting; other
    origins than those in the International Tables are not possible.
    """
    table = wyckoff_table()
    group = np.array([operation(m, v) for m, v in zip(
        xtal.symmetry_matrix, xtal.symmetry_vector)])
    axes = np.eye(3)
    sites = table.get(operation_set(group[:, :3, :3], group[:, :3, 3]))
    if sites is None:
        for _, hall, axes, _ in space_group_settings().get(xtal.space_group, []):
            standard = hall_operations(hall)
            if same_group(group, change_axes(standard, axes)):
                group = standard
                sites = table.get(operation_set(group[:, :3, :3],
                                                group[:, :3, 3]))
                break
    if sites is None:
        return ['?'] * len(positions)

    matrix, vector = group[:, :3, :3], group[:, :3, 3]
    cells = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3), -1).reshape(-1, 3)
    letters = []
    for position in positions:
        position = axes @ position
        multiplicity = site_multiplicity(matrix, vector, position)
        equivalent = (matrix @ position + vector) % 1
        points = (equivalent[:, None] + cells).reshape(-1, 3)
        best = (2e-3, '?')  # distance and letter
        for m, letter, xyz in sites:
            if m != multiplicity:
                continue
            # distance to the point, line or plane, such as x,2x,1/4
            form, start = symop_convert(xyz[:1])
            form, start = form[0], start[0]
            away = np.eye(3) - form @ np.linalg.pinv(form)
            distance = np.linalg.norm((points - start) @ away.T, axis=1).min()
            if distance < best[0]:
                best = (distance, letter)
        letters.append(best[1])
    return letters


def xyz_string(matrix, vector):
    """a symmetry operation as text, x+1/2,-y,z"""
    text = []
    for row, shift in zip(matrix, vector):
        part = "".join(("+" if m > 0 else "-") + axis
                       for m, axis in zip(row, "xyz") if abs(m) > 0.5)
        shift = fractions.Fraction(float(shift % 1)).limit_denominator(48)
        text.append(part.removeprefix("+") + (f"+{shift}" if shift else ""))
    return ",".join(text)


def with_uncertainty(value, sigma, digits=5):
    """a number as in a .cif, 0.2755(4), or without a known uncertainty"""
    if not np.isfinite(sigma) or sigma <= 0:
        return f"{value:.{digits}f}"
    # two digits when the uncertainty starts with 1
    digits = max(int(np.ceil(-np.log10(sigma) + np.log10(1.95))), 0)
    return f"{value:.{digits}f}({round(sigma * 10**digits)})"


def electron_wavelength(voltage_kv):
    """wavelength in a vacuum, Angstroms"""
    volts = voltage_kv * 1000.0
    return h / np.sqrt(2.0 * m_e * e * volts
                       * (1.0 + e * volts / (2.0 * m_e * c**2))) / angstrom


def formula_sum(xtal, basis):
    """
    The formula of one formula unit in the order of Hill (C, H, then the
    alphabet), the number of these in the unit cell and the formula weight,
    from the atoms.  A shared site counts as one, so (Ca,Sr)TiO3 is
    Ca0.6 O3 Sr0.4 Ti.
    """
    count, sites, weight = {}, [], 0.0
    for j in range(basis.n_atoms):
        m = site_multiplicity(xtal.symmetry_matrix, xtal.symmetry_vector,
                              basis.atom_position[j])
        sites.append(m)
        element = re.match(r"[A-Za-z]{1,2}", basis.type_symbol[j]).group()
        count[element] = count.get(element, 0) + m * basis.occupancy[j]
        weight += m * basis.occupancy[j] \
            * fu.atomic_weights[int(basis.atomic_number[j]) - 1]
    first = np.unique(basis.mult_occ, return_index=True)[1]
    total = {}  # of sites with the same atoms
    for j in first:
        key = tuple(sorted(basis.type_symbol[k] for k in np.flatnonzero(
            basis.mult_occ == basis.mult_occ[j])))
        total[key] = total.get(key, 0) + sites[j]
    units = int(np.gcd.reduce(list(total.values())))
    first = ["C", "H"] if "C" in count else []
    order = [x for x in first if x in count] + sorted(set(count) - set(first))
    text = [x if abs(count[x] / units - 1) < 5e-4 else
            f"{x}{round(count[x] / units, 3):g}" for x in order
            if count[x] / units >= 5e-4]
    return " ".join(text), units, weight / units


def crystal_system(number):
    """name of the crystal system of a space group"""
    return next(name for last, name in (
        (2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
        (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"),
        (230, "cubic")) if number <= last)


def refinement_details(xtal, basis, rc):
    """how the structure was refined, in words, for the .cif"""
    kinds = {10: "structure factors", 11: "structure factors",
             20: "atom coordinates", 21: "occupancies",
             22: "isotropic displacement parameters",
             40: "convergence angle", 41: "accelerating voltage",
             42: "thickness gradient", 43: "thickness gradient", 44: "blur",
             50: "kappa of the valence shells", 51: "valence populations",
             52: "charges"}
    kinds.update(dict.fromkeys(range(23, 29), "anisotropic displacement parameters"))
    kinds.update(dict.fromkeys(range(30, 36), "unit cell"))
    types = np.ravel(rc.refined_variable_type) \
        if rc.refined_variable_type is not None else []
    refined = list(dict.fromkeys(kinds[int(t)] for t in types if int(t) in kinds))
    fixed = [name for name in ("unit cell", "atom coordinates", "occupancies")
             if name not in refined]
    if not any("displacement" in name for name in refined):
        fixed.append("displacement parameters")
    factors = ("Kirkland", "Lobato", "Peng", "Doyle & Turner", "Coppens RHF",
               "Bunge RHF")
    absorption = ("none", "proportional", "Bird & King, parameters of Thomas")
    text = ["Dynamical refinement with Bloch waves against "
            + ("continuous rotation electron diffraction (cRED) data."
               if rc.cred_file else "digital large-angle convergent beam "
               "electron diffraction (D-LACBED) patterns.")]
    if refined:
        text.append("Refined: thickness, " + ", ".join(refined) + ".")
    text.append("Not refined, as in the starting structure: "
                + ", ".join(fixed) + ". Values without an uncertainty were "
                "not refined, or are fixed by symmetry.")
    if rc.stages:
        stage = rc.stages[-1]
        if not rc.cred_file:
            text.append(f"Beam direction {vector_text(rc.incident_beam_direction)}.")
            if stage.patterns is not None:
                text.append(f"Number of patterns {np.size(stage.patterns)}.")
        text.append(f"Thickness {with_uncertainty(stage.thickness/10, stage.thickness_sigma/10, 2)} nm.")
        text.append(f"Figure of merit {100*stage.misfit:.3f} %"
                    + ("." if rc.cred_file else ", the mean over all patterns "
                       "of 1 - correlation" + (", with one intensity scale."
                                               if rc.common_scale else ".")))
    if rc.scatter_factor_method is not None:
        text.append(f"Atomic scattering factors: {factors[rc.scatter_factor_method]}.")
    if rc.absorption_method is not None:
        text.append(f"Absorption: {absorption[rc.absorption_method]}.")
    text.append("Uncertainties are one standard deviation, from the scatter "
                "between " + ("reflections" if rc.cred_file else "patterns")
                + ", and do not include errors of the model. R factors and a "
                "list of reflections, as for X-ray data, do not apply.")
    return " ".join(text)


def vector_text(v):
    """[1 -1 0]"""
    return "[" + " ".join(f"{x:g}" for x in v) + "]"


def text_field(text):
    """a long text for a .cif, ASCII, in lines of less than 80 characters"""
    text = text.encode("ascii", "replace").decode()
    return [";", *(" " + line for line in textwrap.wrap(text, 76)), ";"]


def write_cif(filename, xtal, basis, rc):
    """
    Writes the refined structure, with what is needed to publish it.

    Refinement does not change the symmetry of a site, so the Wyckoff symbols
    are those of the starting structure.  All names are in the core dictionary
    of the IUCr, except those that start with _felix.
    """
    n = basis.n_atoms
    s_xyz, s_occ, s_b = np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    s_u, s_cell = np.zeros((n, 3, 3)), np.zeros(6)
    if rc.covariance is not None:
        for k, typ in enumerate(rc.refined_variable_type):
            if not rc.applies(k):  # of another data set
                continue
            j, sigma = rc.atom_refine_flag[k], rc.refined_variable_sigma[k]
            same_site = basis.mult_occ == basis.mult_occ[j]
            if typ == 20:
                s_xyz[same_site] = np.hypot(
                    s_xyz[same_site], np.abs(rc.atom_refine_vec[k]) * sigma)
            elif typ == 21:
                s_occ[j] = sigma
            elif typ == 22:
                s_b[same_site if rc.same_b else j] = sigma
                for group in rc.equal_b:
                    if basis.mult_occ[j] in basis.mult_occ[list(group)]:
                        s_b[np.isin(basis.mult_occ,
                                    basis.mult_occ[list(group)])] = sigma
            elif 23 <= typ <= 28:
                s_u[j] = np.hypot(s_u[j], np.abs(rc.atom_refine_vec[k]) * sigma)
            elif 30 <= typ <= 35:
                same = xtal.same_lengths if typ < 33 else xtal.same_angles
                for m in next(x for x in same if (typ - 30) % 3 in x):
                    s_cell[m + 3 * (typ > 32)] = sigma
        # atoms that take up the rest of a site
        for site in set(basis.mult_occ):
            refined = [k for k in np.flatnonzero(rc.refined_variable_type == 21)
                       if basis.mult_occ[rc.atom_refine_flag[k]] == site]
            others = [j for j in np.flatnonzero(basis.mult_occ == site)
                      if j not in [rc.atom_refine_flag[k] for k in refined]]
            if refined and others:
                total = np.sqrt(rc.covariance[np.ix_(refined, refined)].sum())
                share = basis.site_share[others]
                s_occ[others] = total * (share / share.sum() if share.sum() > 0
                                         else 1 / len(others))
        for first, second, _, m_1, m_2 in rc.exchange:
            s_occ[second] = s_occ[first] * m_1 / m_2
    s_cell[3:] = np.degrees(s_cell[3:])
    cell = [xtal.cell_a, xtal.cell_b, xtal.cell_c, *np.degrees(
        [xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma])]
    unit = isotropic_u(xtal, 1.0)
    b_iso = equivalent_b(xtal, basis.u_aniso)
    u_eq = b_iso / (8 * np.pi**2)
    extra = rc.scatter_factor_method > 3
    known = basis.wyckoff is not None and len(basis.wyckoff) == n
    formula, units, weight = formula_sum(xtal, basis)
    a, b, g = (np.cos(np.radians(x)) for x in cell[3:])
    volume = np.prod(cell[:3]) * np.sqrt(1 - a*a - b*b - g*g + 2*a*b*g)
    name = str(xtal.chemical_formula).replace("'", "")
    lines = ["data_" + (re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "felix"),
             f"_audit_creation_date {time.strftime('%Y-%m-%d')}",
             "_audit_creation_method 'Felix, Bloch wave refinement'",
             "_computing_structure_refinement",
             *text_field(f"Felix {get_git()[:8]}, "
                         "https://github.com/WarwickMicroscopy/Felix-python"),
             f"_chemical_formula_structural '{name}'",
             f"_chemical_formula_sum '{formula}'",
             f"_chemical_formula_weight {weight:.2f}",
             f"_cell_formula_units_Z {units}"]
    lines += [f"_cell_{name} {with_uncertainty(x, s)}" for name, x, s in zip(
        ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta",
         "angle_gamma"), cell, s_cell)]
    lines += [f"_cell_volume {volume:.3f}",
              "_cell_measurement_temperature ?",
              "_exptl_crystal_density_diffrn "
              f"{units * weight * atomic_mass * 1e27 / volume:.3f}",
              f"_space_group_name_H-M_alt '{xtal.space_group_symbol}'"]
    if xtal.space_group_number:
        lines += [f"_space_group_IT_number {xtal.space_group_number}",
                  "_space_group_crystal_system "
                  + crystal_system(xtal.space_group_number)]
    lines += ["_diffrn_ambient_temperature ?",
              "_diffrn_radiation_probe electron",
              "_diffrn_radiation_type electron"]
    if rc.accelerating_voltage_kv:
        lines += ["_diffrn_radiation_wavelength "
                  f"{electron_wavelength(rc.accelerating_voltage_kv):.5f}",
                  f"_diffrn_source_voltage {rc.accelerating_voltage_kv:g}"]
    lines += ["_diffrn_measurement_method '"
              + ("continuous rotation" if rc.cred_file else "D-LACBED") + "'"]
    lines += ["_refine_special_details",
              *text_field(refinement_details(xtal, basis, rc))]
    lines += ["loop_", "_space_group_symop_id", "_space_group_symop_operation_xyz"]
    lines += [f"{k+1} '{xyz_string(m, v)}'" for k, (m, v) in enumerate(
        zip(xtal.symmetry_matrix, xtal.symmetry_vector))]
    lines += ["loop_"] + ["_atom_site_" + name for name in (
        "label", "type_symbol", "site_symmetry_multiplicity", "Wyckoff_symbol",
        "fract_x", "fract_y", "fract_z", "occupancy", "U_iso_or_equiv",
        "adp_type")]
    anisotropic = [j for j in range(n) if np.abs(
        basis.u_aniso[j] - u_eq[j] * unit).max() > 1e-7]
    for j in range(n):
        items = [basis.atom_label[j], basis.type_symbol[j], str(site_multiplicity(
            xtal.symmetry_matrix, xtal.symmetry_vector, basis.atom_position[j])),
            basis.wyckoff[j] if known else "?"]
        items += [with_uncertainty(x, s) for x, s in zip(
            basis.atom_position[j], s_xyz[j])]
        items += [with_uncertainty(basis.occupancy[j], s_occ[j], 4),
                  with_uncertainty(u_eq[j], s_b[j] / (8 * np.pi**2), 6),
                  "Uani" if j in anisotropic else "Uiso"]
        lines.append(" ".join(items))
    # B = 8 pi^2 U again, as in felix.inp; U is the standard for publication
    lines += ["loop_", "_felix_atom_site_label", "_felix_atom_site_B_iso"]
    lines += [f"{basis.atom_label[j]} {with_uncertainty(b_iso[j], s_b[j], 4)}"
              for j in range(n)]
    if extra:  # valence shells, not in the CIF dictionary
        lines += ["loop_"] + ["_felix_valence_" + x
                              for x in ("label", "kappa", "pv")]
        lines += [f"{basis.atom_label[j]} {basis.kappa[j]:.4f} {basis.pv[j]:.4f}"
                  for j in range(n)]
    if anisotropic:
        index = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
        lines += ["loop_", "_atom_site_aniso_label"]
        lines += [f"_atom_site_aniso_U_{a+1}{b+1}" for a, b in index]
        for j in anisotropic:
            lines.append(" ".join([basis.atom_label[j]] + [with_uncertainty(
                basis.u_aniso[j, a, b], s_u[j, a, b], 6) for a, b in index]))
    with open(filename, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"Refined structure saved in {filename}")


def cell_constraints(xtal):
    """
    Which lattice parameters are the same, or fixed, because of the symmetry.
    Returns two lists of groups of axes (0, 1, 2), for lengths and angles:
    ([[0, 1], [2]], [[1]]) means a = b, and only beta can change.
    It comes from the operations, so there is no need to know the setting.
    """
    R = xtal.symmetry_matrix

    def groups(related):
        result = []
        for k in range(3):
            if related[k, k] and not any(k in g for g in result):
                result.append([m for m in range(3) if related[k, m]])
        return result

    lengths = np.any([np.abs(np.abs(m) - 1) < 1e-6
                      for m in R[np.all(np.abs(R).sum(axis=1) < 1.5, axis=1)]],
                     axis=0)
    # hexagonal axes: some of the operations are not permutations of the axes
    if np.any(np.all(np.abs(np.abs(R[:, :, 0]) - [0, 1, 0]) < 1e-6, axis=1)):
        lengths[0, 1] = lengths[1, 0] = True
    angles = np.zeros((3, 3), dtype=bool)
    pairs = ((1, 2), (0, 2), (0, 1))
    for k, (i, j) in enumerate(pairs):
        change = np.zeros((3, 3))
        change[i, j] = change[j, i] = 1
        mean = np.mean(R.transpose(0, 2, 1) @ change @ R, axis=0)
        # what is left must not change the lengths
        if np.abs(np.diag(mean)).max() < 1e-6:
            angles[k] = [abs(mean[a, b]) > 1e-6 for a, b in pairs]
    return groups(lengths), groups(angles)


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


def equivalent_b(xtal, u):
    """equivalent isotropic B for a set of tensors U_ij, size [n, 3, 3]"""
    inverse = np.linalg.inv(isotropic_u(xtal, 1.0))
    return 8 * np.pi**2 * np.trace(u @ inverse, axis1=1, axis2=2) / 3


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
    return right_angles(site_symmetry(xtal, position).mean(axis=0).T)


def right_angles(moves):
    """
    Independent unit vectors for the same moves.  The coordinate along each
    direction is a dot product, which needs directions at right angles.
    """
    moves, _ = row_reduce(moves)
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
    """positions and displacement tensors of all atoms in the microscope frame"""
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


def plane_wave(hkl, position):
    """
    exp(-2 pi i hkl.position) for a list of indices.  It is a product of three
    factors, from short tables for h, k and l.
    """
    result = 1
    for index, x in zip(np.asarray(hkl, dtype=int).T, position):
        low = index.min()
        table = np.exp(-2j * np.pi * x * np.arange(low, index.max() + 1))
        result = result * table[index - low]
    return result


def structure_factors(xtal, basis, cell, rc, hkl, velocity=None, atoms=None):
    """
    Sum of the scattering factors of all atoms in the unit cell, in Angstroms,
    for a list of indices [n, 3]: the elastic and the absorptive part.

    The absorption of Bird & King needs the electron velocity, without it the
    second part is zero.  The table is for isotropic B.  It comes from an
    integral over the plane at right angles to the beam, so for an anisotropic
    atom we use the mean of U in that plane.

    With atoms, a list of numbers in the basis, only these are in the sum.
    """
    g = hkl @ np.array([xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
    g_mag, back = np.unique(np.round(np.linalg.norm(g, axis=1), 6),
                            return_inverse=True)
    elastic = np.zeros(len(g), dtype=np.complex128)
    absorbed = np.zeros(len(g), dtype=np.complex128)
    # atoms of the same kind have the same f, and f' if B is the same too
    scattering, absorbing = {}, {}
    for i in range(basis.n_atoms) if atoms is None else atoms:
        kind = (basis.atomic_number[i],) + (
            (basis.kappa[i], basis.pv[i]) if rc.scatter_factor_method in (4, 5)
            else ())
        if kind not in scattering or rc.plot > 2:  # which plots each atom
            scattering[kind] = scattering_factor(xtal, basis, rc, g_mag, i)
        f_g = scattering[kind][back]
        # The Structure Factor Equation
        for k in np.flatnonzero(cell.basis_atom_index == i):
            debye_waller = np.sum((g @ cell.u_aniso_m[k]) * g, axis=1)
            wave = basis.occupancy[i] * np.exp(-debye_waller / 2) \
                * plane_wave(hkl, cell.atom_position[k])
            elastic += f_g * wave
            if rc.absorption_method == 2 and velocity:
                # only vibrations at right angles to the beam count
                u = cell.u_aniso_m[k]
                b = basis.atomic_number[i], round(4 * np.pi**2 * (
                    np.trace(u) * 2 / 3 if rc.cred_file  # all directions
                    else u[0, 0] + u[1, 1]), 8)
                if b not in absorbing:
                    absorbing[b] = rc.absorption_scale * f_thomas(
                        g_mag, b[1], b[0], velocity)[back]
                absorbed += absorbing[b] * wave
    return elastic, absorbed


def Fg_matrix(xtal, basis, cell, bloch, rc):
    """
    Makes the matrix of structure factors U[g-h] for all pairs of beams in
    the pool, bloch.ug_matrix, size [n_hkl, n_hkl].

    The same g-h occurs many times, so each different one is calculated once.
    Structure factors that are refined (mode A) replace the elastic part.
    """
    n = bloch.n_hkl
    index = bloch.hkl_indices.astype(np.int64)
    diff = (index[:, None, :] - index[None, :, :]).reshape(-1, 3)
    span = 2 * np.abs(diff).max() + 1
    code = ((diff[:, 0] * span) + diff[:, 1]) * span + diff[:, 2]
    _, first, inverse = np.unique(code, return_index=True, return_inverse=True)
    diff = diff[first]
    total, absorbed = structure_factors(xtal, basis, cell, rc, diff,
                                        bloch.electron_velocity)
    if xtal.structure_factors:
        pot.apply_groups(xtal.structure_factors, diff, total,
                         xtal.cell_volume / pot.VOLTS)
    if rc.absorption_method == 1:  # proportional model
        absorbed = 0.01 * rc.absorption_per * total
    total = total + 1j * absorbed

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


@functools.lru_cache(maxsize=None)
def heavy_atom(Z):
    """
    Orbitals and numbers of electrons of the atoms Cs to Lr, Z = 55-103, from
    the tables of Koga et al., Theor. Chem. Acc. 104, 411 (2000), file
    k00heavy.zip (https://ajit.ext.unb.ca/download.htm).  Hartree-Fock, not
    relativistic.  Returns two dictionaries, {orbital: [n, zeta, C]} and
    {orbital: number of electrons}
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'k00heavy.zip')
    with zipfile.ZipFile(path) as tables:
        name = next((n for n in tables.namelist() if n.startswith(f"{Z:03d}")), None)
        if name is None:
            raise ValueError(f"No orbitals for atomic number {Z}")
        lines = tables.read(name).decode('latin1').splitlines()
    rows, columns = {}, []
    for words in (line.split() for line in lines):
        if len(words) > 1 and re.fullmatch('[SPDF]', words[0]) \
                and re.fullmatch(r'\d[SPDF]', words[1]):
            columns = [w.lower() for w in words[1:]]  # a new block, s, p, d or f
            rows.update({orbital: [] for orbital in columns})
        elif columns and len(words) == len(columns) + 2 \
                and re.fullmatch(r'\d[SPDF]', words[0]):
            for orbital, value in zip(columns, words[2:]):
                rows[orbital].append([float(words[0][0]), float(words[1]),
                                      float(value)])
    orbitals = {orbital: np.array(row).T for orbital, row in rows.items()}
    # the closed shells are full, the others are listed, e.g. 6S(2)5D(10)6P(3)
    electrons = {orbital: fu.orbital_capacity[orbital[1]] for orbital in rows}
    electrons.update({(n + l).lower(): int(count) for n, l, count in
                      re.findall(r'(\d)([SPDF])\((\d+)\)', lines[0])})
    return orbitals, electrons


def electron_configuration(Z):
    """shells and numbers of electrons of a neutral atom"""
    if Z > 54:
        return dict(heavy_atom(Z)[1])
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
    }

    if Z in exceptions:
        d, s, d_occ, s_occ = exceptions[Z]
        occ[d] = d_occ
        occ[s] = s_occ

    return occ


def core_valence(occ, Z):
    # only include occupied orbitals
    """divides the electrons of an atom into core and valence shells"""
    orbitals = [o for o in occ if occ[o] > 0]
    max_n = max(int(o[0]) for o in orbitals)

    # Main group
    if Z <= 20 or 31 <= Z <= 36 or Z == 46 or 49 <= Z <= 54 or 81 <= Z <= 88:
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
    """the core and valence orbitals of an element, for the kappa formalism"""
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
    Both use the tables of Koga et al. for atoms heavier than Xe (heavy_atom).
    returns C*N, zeta, n
    """
    if Z > 54:
        n, zeta, c_jln = heavy_atom(Z)[0][orbital]
    else:
        table = fu.coppens_coefficients if method == 4 else fu.bunge_coefficients
        data = table[Z][orbital]
        zeta = np.asarray(data['Z_jl'], dtype=float)
        n = np.asarray(data['n'], dtype=float)
        c_jln = np.asarray(data['C_jln'], dtype=float)
    norm = (2*zeta)**(n + 0.5) / np.sqrt(np.exp(gammaln(2*n + 1)))
    return c_jln * norm, zeta, n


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
    return np.copy(shell_factor_table(
        Z, tuple((o, occupation[o]) for o in orbitals), method, q.tobytes()))


@functools.lru_cache(maxsize=256)
def shell_factor_table(Z, orbitals, method, q):
    """as shell_factor, for arguments that lru_cache can compare"""
    q = np.frombuffer(q)
    f_x = np.zeros_like(q)
    q3 = np.maximum(q, 1e-6)[:, None, None]
    for orbital, electrons in orbitals:
        c_n, zeta, n = slater(Z, orbital, method)
        zz = zeta[:, None] + zeta[None, :]
        nn = n[:, None] + n[None, :]
        f_x += electrons * np.sum(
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

    The orbitals of atoms heavier than Xe are not relativistic.  For these the
    neutral atom is that of Kirkland, which is relativistic, and the orbitals
    only give the change made by pv and kappa.

    g_pool_mag : 1D array of g magnitudes (including 2 pi), 1/A
    i : index of the atom in the basis
    """
    Z = basis.atomic_number[i]
    orbi = orb(Z)
    occ, method = orbi['occupation'], rc.scatter_factor_method
    # the orbitals are in units of the Bohr radius
    q = g_pool_mag * xtal.bohr_radius
    # expansion of the valence shell by kappa changes the scale of q
    f_valence = shell_factor(Z, orbi['valence_orbitals'], occ, method,
                             q / basis.kappa[i])
    f_valence *= basis.pv[i] / orbi["pv"]

    # Mott-Bethe, with sin(theta)/lambda = g/(4 pi).  g=0 is infinite for a
    # charged atom, it is not used in the calculation
    f_k = f_kirkland(Z, g_pool_mag).ravel()
    far = g_pool_mag > 1e-6
    f_e = np.array(f_k)
    convert = 16 * np.pi**2 * xtal.mott / g_pool_mag[far]**2
    if Z > 54:
        neutral = shell_factor(Z, orbi['valence_orbitals'], occ, method, q)
        f_e[far] += convert * (neutral[far] - f_valence[far])
        f_core = Z - neutral  # only for the plot
        f_core[far] -= f_k[far] / convert
    else:
        f_core = shell_factor(Z, orbi['core_orbitals'], occ, method, q)
        f_e[far] = convert * (Z - f_core[far] - f_valence[far])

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
    """the version of the code, the git commit"""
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
