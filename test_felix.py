# -*- coding: utf-8 -*-
"""
Tests for Felix, about three minutes:   python -m pytest test_felix.py

Most use a made-up crystal and simulated 'experimental' data, and no input files.
"""
import json
import os
import pathlib
import re
import sys
import numpy as np
import pytest
from PIL import Image
from scipy.linalg import eig, expm, solve

import combine_results
import felixrefine as felix
from pylix_modules import cred
from pylix_modules import corrected
from pylix_modules import figures
from pylix_modules import pylix as px
from pylix_modules import pylix_class as pc
from pylix_modules import pylix_dicts as fu
from pylix_modules import report
from pylix_modules import simulate as sim
from pylix_modules import strategy as st
from pylix_modules import potential as pot

CIF = """data_test
_chemical_formula_sum 'O3 Sr Ti'
_cell_length_a 3.95
_cell_length_b 3.95
_cell_length_c 4.05
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 4 m m'
_space_group_IT_number 99
loop_
_space_group_symop_id
_space_group_symop_operation_xyz
1 '-x, y, z'
2 'x, -y, z'
3 '-y, -x, z'
4 'y, x, z'
5 'y, -x, z'
6 '-y, x, z'
7 '-x, -y, z'
8 'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_symmetry_multiplicity
_atom_site_Wyckoff_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_B_iso_or_equiv
Sr1 Sr2+ 1 a 0 0 0 0.7 0.6
Ca1 CA2+ 1 a 0 0 0 0.3 0.6
Ti1 Ti4+ 1 b 0.5 0.5 0.52 1 0.4
O1 O2- 1 b 0.5 0.5 0.03 1 0.8
O2 O2- 2 c 0.5 0 0.55 1 0.8
"""
INP = """
write_flag = 0
scatter_factor_method = 0
absorption_method = 2
min_reflection_pool = 150
min_strong_beams = 70
g_limit = 0.0
incident_beam_direction = [1, 0, 0]
x_direction = [0, 0, 1]
normal = [1, 0, 0]
initial_thickness = 500.0
final_thickness = 0.0
delta_thickness = 20.0
debye_waller_constant = 0.0
absorption_per = 10.0
convergence_angle = 0.6
accelerating_voltage_kv = 200.0
image_radius = 18
plot = 0
image_processing = 0
blur_radius = 0.0
debug = 0
refine_mode = 'S'
correlation_type = 4
atomic_sites = [0]
precision = 0.0005
"""
HKL = "[0, 0, 1]\n[0, 0, -1]\n[0, 0, 2]\n[0, 1, 0]\n[0, 1, 1]\n[0, 2, 0]\n"


@pytest.fixture
def make(tmp_path):
    """returns a function that prepares a calculation"""
    def f(**changes):
        (tmp_path / "felix.cif").write_text(CIF)
        (tmp_path / "felix.hkl").write_text(HKL)
        (tmp_path / "felix.inp").write_text(INP + "".join(
            f"{key} = {value!r}\n" for key, value in changes.items()))
        return felix.read_inputs(str(tmp_path))
    return f


def refine(here):
    """one refinement, ending with a simulation without binning"""
    scan = np.copy(here[6].thickness)
    sim.start_refinement(here)
    sim.refine_together(here)
    sim.final_simulation(here, scan)


@pytest.mark.parametrize("change, message", [
    (dict(refine_mode='X'), "refine_mode X"),
    (dict(refine_mode='BX'), "refine_mode X"),
    (dict(refine_mode='B', refine_stages=['B', 'BX']), "refine_mode X"),
    (dict(refine_mode='B', correlation_type=2), "correlation_type must be"),
    (dict(refine_mode='B', correlation_type=6), "correlation_type must be")])
def test_removed_options(make, change, message):
    """options that no longer exist stop with an explanation"""
    with pytest.raises(ValueError, match=message):
        make(**change)
    make(refine_mode='O', correlation_type=0)  # nothing is compared


def test_tables():
    """atomic numbers and space group numbers are complete"""
    assert list(fu.atomic_number_map.values()) == list(range(1, 104))
    assert fu.atomic_number_map['Ca'] == 20 and fu.atomic_number_map['Sn'] == 50
    assert set(fu.space_groups.values()) == set(range(1, 231))


def test_scattering_factors():
    """the parameterisations agree with each other"""
    g = 2 * np.pi * np.array([0.2, 0.5, 1.0, 2.0])
    for z in range(3, 99):
        kirkland = px.f_kirkland(z, g).ravel()
        assert np.allclose(px.f_lobato(z, g).ravel(), kirkland, rtol=0.12), z
    xtal, rc = pc.Crystal(), pc.RunControl()
    rc.plot = 0
    for method in (4, 5):
        rc.scatter_factor_method = method
        for z in (8, 14, 22):
            orbitals = px.orb(z)
            basis = pc.Basis(atomic_number=[z], kappa=np.ones(1),
                             pv=np.array([orbitals["pv"]]), atom_label=["x"])
            f = px.f_kappa(xtal, basis, rc, g, 0)
            assert np.allclose(f, px.f_kirkland(z, g).ravel(), rtol=0.04), z


def test_heavy_atom_orbitals():
    """orbitals of Cs to Lr: number of electrons, neutral atoms and ions"""
    q = np.array([0, 0.5, 2.0, 6.0])  # 1/Bohr
    xtal, rc = pc.Crystal(), pc.RunControl()
    rc.plot, rc.scatter_factor_method = 0, 4
    for z in range(55, 104):
        atom = px.orb(z)
        occ, shells = atom['occupation'], atom['core_orbitals'] + atom['valence_orbitals']
        assert sum(occ.values()) == z and atom['pc'] + atom['pv'] == z, z
        # f_x(0) is the number of electrons if the orbitals are normalised
        f_x = px.shell_factor(z, shells, occ, 4, q)
        assert np.isclose(f_x[0], z, rtol=1e-5), z
        g = q[1:] / xtal.bohr_radius
        if z < 99:  # the whole atom, not relativistic, against the median of
            # three tables: Po is 8% low in Kirkland's and Ir in Lobato's
            table = np.median([f(z, g).ravel() for f in (
                px.f_kirkland, px.f_lobato, px.f_peng)], axis=0)
            f_e = 16 * np.pi**2 * xtal.mott * (z - f_x[1:]) / g**2
            assert np.allclose(f_e, table, rtol=0.12), z
        basis = pc.Basis(atomic_number=[z], kappa=np.ones(1),
                         pv=np.array([float(atom["pv"])]), atom_label=["x"])
        assert np.allclose(px.f_kappa(xtal, basis, rc, g, 0),
                           px.f_kirkland(z, g).ravel()), z
        # an ion at small g is a point charge, at large g the same as the atom
        basis.pv -= 0.5
        g = np.array([1e-3, 25.0])
        change = px.f_kappa(xtal, basis, rc, g, 0) - px.f_kirkland(z, g).ravel()
        point = 0.5 * 16 * np.pi**2 * xtal.mott / g**2
        assert np.isclose(change[0], point[0], rtol=1e-3), z
        assert abs(change[1]) < 0.01 * point[1], z


def test_absorption():
    """f' for Sr, compared with the integral of Bird & King at 200 kV"""
    s = np.array([0, .125, .25, .5])
    f = px.f_thomas(4 * np.pi * s, 0.5, 38, 2.0845e8)
    assert np.allclose(f, [0.2155, 0.2113, 0.2010, 0.1725], rtol=0.03)


def test_absorption_integral():
    """
    f' = (2h/mv) times the integral of f(s/2+s') f(s/2-s') (1 - exp(-2B(s'^2
    - s^2/4))) over all s', done numerically without the table of Thomas
    """
    r = np.concatenate([[0], np.geomspace(1e-3, 12, 400)])
    r, dr = (r[1:] + r[:-1]) / 2, np.diff(r)
    angle = (np.arange(60) + 0.5) * np.pi / 60
    x, y = np.outer(r, np.cos(angle)), np.outer(r, np.sin(angle))
    v = 2.0845e8
    for z, b in ((8, 0.7), (22, 0.4), (41, 0.45), (79, 0.6)):
        for s in (0, 0.25, 0.5, 1.0):
            f1, f2 = [px.f_kirkland(z, 4 * np.pi * np.hypot(s/2 + a, y).ravel())
                      .reshape(x.shape) for a in (x, -x)]
            integral = np.sum(f1 * f2 * (r * dr)[:, None] * (1 - np.exp(
                -2 * b * (r[:, None]**2 - s**2 / 4)))) * 2 * np.pi / 60
            f = 2 * 6.62607e-34 / (9.10938e-31 * v) * 1e10 * integral
            assert np.isclose(px.f_thomas(np.array([4 * np.pi * s]), b, z, v)[0],
                              f, rtol=0.03), (z, s)


def test_absorption_of_anisotropic_atoms(make):
    """only vibrations at right angles to the beam matter for absorption"""
    def absorption(along, across):
        xtal, basis, cell, hkl, bloch, cbed, rc = e = make()
        # the beam is along x.  Not O2, two atoms turned by 90 degrees
        basis.u_aniso[:4] = np.diag([along, across, across])
        sim.simulate(*e)
        zone = bloch.hkl_indices[:, 0] == 0
        u = bloch.ug_matrix[np.ix_(zone, zone)]
        return np.linalg.norm(u - u.conj().T)
    first = absorption(0.005, 0.005)
    assert np.isclose(absorption(0.010, 0.005), first, rtol=1e-3)
    assert absorption(0.005, 0.010) > 1.15 * first


def test_symop_convert():
    matrix, vector = px.symop_convert(["-y+1/2, x-y, z+0.25", "1/3+x, y, -Z"])
    assert np.allclose(matrix[0], [[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    assert np.allclose(vector, [[0.5, 0, 0.25], [1/3, 0, 0]])
    assert np.allclose(matrix[1], np.diag([1, 1, -1]))


def crystal(a, b, c, alpha=90, beta=90, gamma=90):
    xtal = pc.Crystal()
    xtal.cell_a, xtal.cell_b, xtal.cell_c = a, b, c
    xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma = np.radians(
        [alpha, beta, gamma])
    return xtal


def symmetry(xtal, name, symops=None, atoms=((0.1, 0.2, 0.3),), mult=None,
             number=None):
    px.find_symmetry(xtal, [name] if name else [], number, None, symops,
                     np.array(atoms), mult)
    return px.cell_constraints(xtal)


def test_all_space_groups():
    """number of operations of all 230 space groups"""
    order = {1: 1, 2: 2, 3: 2, 9: 4, 10: 4, 12: 8, 16: 4, 22: 16, 47: 8,
             62: 8, 69: 32, 75: 4, 99: 8, 123: 16, 141: 32, 146: 9, 166: 36,
             194: 24, 198: 12, 205: 24, 216: 96, 221: 48, 227: 192, 230: 96}
    assert len(fu.hall_symbols) == 230
    for number, symbol in enumerate(fu.hall_symbols, 1):
        groups = [px.hall_operations(s) for s in symbol.split("|")]
        if number in order:
            assert len(groups[0]) == order[number], number


@pytest.mark.parametrize("name, number", [
    ("P n m a", 62), ("P b n m", 62), ("Pcmn", 62), ("Pcnm", 53),
    ("P 21/n 21/m 21/a", 62), ("C m c e", 64), ("Cmca", 64), ("B b c m", 64),
    ("P 2(1)/c", 14), ("P 1 1 21/b", 14), ("I 2/a", 15), ("F d -3 m Z", 227),
    ("Fm3m", 225), ("H 3 2", 155), ("R -3 c :R", 167), ("F 4/m m m", 139),
    ("P 3 1 2", 149), ("P 31 2 1", 152), ("P n -3 m (origin choice 2)", 224)])
def test_names(name, number):
    found, _ = px.tidy_symbol(name)
    assert {x[0] for x in px.space_group_settings()[found]} == {number}


def test_settings():
    """operations from a name, and lattice parameters that can change"""
    # the mirror plane is perpendicular to b in Pnma and to c in Pbnm
    xtal = crystal(5.4, 5.5, 7.6)
    assert symmetry(xtal, "P b n m") == ([[0], [1], [2]], [])
    assert len(px.allowed_moves(xtal, [0.1, 0.2, 0.25])) == 2
    assert px.allowed_moves(xtal, [0.1, 0.2, 0.25])[:, 2].tolist() == [0, 0]
    # monoclinic, unique axis from the cell
    assert symmetry(crystal(5, 6, 7, beta=100), "P21/n") == (
        [[0], [1], [2]], [[1]])
    assert symmetry(crystal(5, 6, 7, gamma=100), "P 1 1 21/n") == (
        [[0], [1], [2]], [[2]])
    assert symmetry(crystal(5, 5, 14, gamma=120), "R 3 c") == ([[0, 1], [2]], [])
    assert symmetry(crystal(5, 5, 5, 60, 60, 60), "R 3 c") == (
        [[0, 1, 2]], [[0, 1, 2]])
    assert symmetry(crystal(5, 5, 5), "F d -3 m:2")[0] == [[0, 1, 2]]
    # which origin: diamond has 8 atoms at 0,0,0 for origin 1
    xtal = crystal(5.6, 5.6, 5.6)
    symmetry(xtal, "F d -3 m", atoms=[(0, 0, 0)], mult=[8])
    assert px.site_multiplicity(xtal.symmetry_matrix, xtal.symmetry_vector,
                                np.zeros(3)) == 8
    with pytest.raises(ValueError, match="two origins"):
        symmetry(crystal(5.6, 5.6, 5.6), "F d -3 m")
    with pytest.raises(ValueError, match="does not fit"):
        symmetry(crystal(5, 6, 7), "P 4 m m")


def test_symmetry_operations(capsys):
    """operations without a name, and an incomplete list"""
    xtal = crystal(5.4, 7.6, 5.5)
    pnma = ["x,y,z", "-x+1/2,-y,z+1/2", "-x,y+1/2,-z", "x+1/2,-y+1/2,-z+1/2",
            "-x,-y,-z", "x+1/2,y,-z+1/2", "x,-y+1/2,z", "-x+1/2,y+1/2,z+1/2"]
    symmetry(xtal, None, pnma)
    assert (xtal.space_group, xtal.space_group_number) == ("Pnma", 62)
    symmetry(xtal, "P n m a", pnma[:5])
    assert len(xtal.symmetry_matrix) == 8
    capsys.readouterr()
    symmetry(xtal, "P b c a", pnma)
    assert "unusual setting" in capsys.readouterr().out
    text = [px.xyz_string(m, v) for m, v in zip(xtal.symmetry_matrix,
                                                xtal.symmetry_vector)]
    matrix, vector = px.symop_convert(text)
    assert np.allclose(matrix, xtal.symmetry_matrix)
    assert np.allclose(vector, xtal.symmetry_vector)


def test_write_cif(make, tmp_path):
    """the refined structure can be read again, with its Wyckoff symbols"""
    first = make(refine_mode='BC', atomic_sites=[0, 1, 2])
    xtal, basis, rc = first[0], first[1], first[6]
    rc.refined_variable_sigma = np.array([.0004, .0012, .013, .02])
    rc.covariance = np.diag(rc.refined_variable_sigma**2)
    basis.u_aniso[4] = np.diag([0.01, 0.02, 0.03])
    make()
    px.write_cif(tmp_path / "felix.cif", xtal, basis, rc)
    text = (tmp_path / "felix.cif").read_text()
    assert "Ti1 Ti4+ 1 b 0.50000 0.50000 0.5200(12)" in text
    assert "0.700(13)" in text and "0.300(13)" in text
    assert max(map(len, text.splitlines())) <= 80 and text.isascii()
    # all names are in the core dictionary of the IUCr, or are our own
    known = """audit_creation_date audit_creation_method
        computing_structure_refinement chemical_formula_structural
        chemical_formula_sum chemical_formula_weight cell_formula_units_Z
        cell_length_a cell_length_b cell_length_c cell_angle_alpha
        cell_angle_beta cell_angle_gamma cell_volume
        cell_measurement_temperature exptl_crystal_density_diffrn
        space_group_name_H-M_alt space_group_IT_number
        space_group_crystal_system space_group_symop_id
        space_group_symop_operation_xyz diffrn_ambient_temperature
        diffrn_radiation_probe diffrn_radiation_type
        diffrn_radiation_wavelength diffrn_source_voltage
        diffrn_measurement_method refine_special_details atom_site_label
        atom_site_type_symbol atom_site_site_symmetry_multiplicity
        atom_site_Wyckoff_symbol atom_site_fract_x atom_site_fract_y
        atom_site_fract_z atom_site_occupancy atom_site_U_iso_or_equiv
        atom_site_adp_type atom_site_aniso_label atom_site_aniso_U_11
        atom_site_aniso_U_22 atom_site_aniso_U_33 atom_site_aniso_U_12
        atom_site_aniso_U_13 atom_site_aniso_U_23""".split()
    names = [x.split()[0] for x in text.splitlines() if x.startswith("_")]
    assert len(set(names)) == len(names)
    assert {x[1:] for x in names if not x.startswith("_felix_")} <= set(known)
    again = felix.read_inputs(str(tmp_path))
    assert np.allclose(again[1].atom_position, basis.atom_position)
    assert np.allclose(again[1].u_aniso, basis.u_aniso, atol=1e-5)
    assert list(again[1].wyckoff) == ['a', 'a', 'b', 'b', 'c']


def test_formula(make):
    """formula, number of formula units and weight come from the atoms"""
    xtal, basis = make()[:2]
    formula, units, weight = px.formula_sum(xtal, basis)
    assert units == 1 and " O3 " in f" {formula} " and " Ti" in formula
    total = sum(px.site_multiplicity(xtal.symmetry_matrix, xtal.symmetry_vector,
                                     basis.atom_position[j]) * basis.occupancy[j]
                * fu.atomic_weights[basis.atomic_number[j] - 1]
                for j in range(basis.n_atoms))
    assert np.isclose(weight * units, total)
    assert abs(px.electron_wavelength(200) - 0.025079) < 1e-6
    for number, name in ((1, "triclinic"), (99, "tetragonal"), (225, "cubic")):
        assert px.crystal_system(number) == name


def test_wyckoff_letters(make, tmp_path):
    """Wyckoff letters from the table, for different settings"""
    xtal = crystal(5.4, 7.6, 5.5)
    symmetry(xtal, "P n m a")
    atoms = [(.02, .25, .99), (0, 0, .5), (.5, .5, .5), (.1, .2, .3)]
    assert px.wyckoff_letters(xtal, atoms) == ['c', 'b', 'a', 'd']
    # the same crystal with other axes
    xtal = crystal(5.5, 5.4, 7.6)
    symmetry(xtal, "P b n m")
    assert px.wyckoff_letters(xtal, [(.99, .02, .25), (.5, 0, 0), (0, 0, 0)]) \
        == ['c', 'b', 'a']
    # a C cell that is not in the table; coordinates with four decimals
    xtal = crystal(5.6, 5.6, 4)
    symmetry(xtal, "C 4 m m")
    assert px.wyckoff_letters(xtal, [(0, 0, .1), (0, .5, .1), (.25, .25, 0)]) \
        == ['a', 'b', 'c']
    xtal = crystal(3, 3, 5, gamma=120)
    symmetry(xtal, "P 63/m m c")
    assert px.wyckoff_letters(xtal, [(.3333, .6667, .25), (.6667, .3333, .25),
                                     (.17, .34, .1)]) == ['c', 'd', 'k']
    # an origin that is not in the International Tables
    xtal = crystal(5, 6, 7)
    symmetry(xtal, None, ["x,y,z", "-x+1/4,-y,-z"])
    assert px.wyckoff_letters(xtal, [(.125, 0, 0)]) == ['?']
    # a .cif without letters
    make()
    text = (tmp_path / "felix.cif").read_text()
    text = text.replace("_atom_site_Wyckoff_symbol\n", "")
    for letter in "abc":
        text = text.replace(f" {letter} 0", " 0")
    (tmp_path / "felix.cif").write_text(text)
    assert felix.read_inputs(str(tmp_path))[1].wyckoff == list("aabbc")


def test_specific_changes(make):
    """
    The part of dI/dp that is specific to one variable, used as a mask, gives
    the same step for it as least squares with all variables.
    """
    everything = make(refine_mode='BC', atomic_sites=[0, 1])
    basis, cbed, rc = everything[1], everything[5], everything[6]
    rng = np.random.default_rng(2)
    d = rng.normal(size=(3, 20, 20, 1))  # two variables and thickness
    d[1] += 5 * d[0]
    difference = 0.3 * d[0] - 0.2 * d[1] + 0.1 * d[2]
    flat = d.reshape(3, -1)
    sim.specific_changes(cbed, basis, rc, d, None, flat @ flat.T)
    mask = cbed.lacbed_sig.reshape(2, -1)
    step = mask @ difference.ravel() / np.sum(mask**2, axis=1)
    assert np.allclose(step, [0.3, -0.2])
    assert np.all(rc.specific < 0.3)


def test_symmetry_of_sites(make):
    """coordinates and displacement parameters that are free to change"""
    xtal, basis, cell, *_ = make()
    assert np.allclose(px.allowed_moves(xtal, [0.5, 0.5, 0.1]), [[0, 0, 1]])
    assert len(px.allowed_moves(xtal, [0.1, 0.2, 0.3])) == 3
    assert np.allclose(px.allowed_moves(xtal, [0.2, 0.2, 0]),
                       [[np.sqrt(.5), np.sqrt(.5), 0], [0, 0, 1]])
    free = px.allowed_u(xtal, [0, 0, 0])
    assert [k for k, _ in free] == [0, 2]
    assert np.allclose(free[0][1], np.diag([1, 1, 0]))
    assert len(px.allowed_u(xtal, [0.1, 0.2, 0.3])) == 6


def test_shared_site(make):
    """occupancies on a site keep their total, and the atoms move together"""
    xtal, basis, cell, hkl, bloch, cbed, rc = make(
        refine_mode='BC', atomic_sites=[0, 1, 2])
    assert basis.mult_occ.tolist() == [0, 0, 2, 3, 4]
    assert rc.refined_variable_type.tolist() == [20, 20, 21, 21]
    rc.refined_variable = np.array([0.02, 0.5, 0.6, 1.0])
    sim.update_variables(xtal, basis, rc)
    assert np.allclose(basis.occupancy[:3], [0.4, 0.6, 1])
    assert np.allclose(basis.atom_position[:2], [0, 0, 0.02])


def test_supplied_inp_can_be_read():
    """felix.inp has a lot of text, some of it with = signs"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'felix.inp')
    settings = px.read_inp_file(path)
    assert all(re.fullmatch(r'\w+', name) for name in settings)
    assert {'refine_mode', 'atomic_sites', 'image_radius',
            'incident_beam_direction', 'output_folder'} <= set(settings)


def test_neutral(make):
    """the last atom balances the charge of the others"""
    xtal, basis, *_, rc = make(refine_mode='J', atomic_sites=[2, 3, 4],
                               scatter_factor_method=4)
    assert rc.atom_refine_flag == [2, 3] and rc.neutral_atom == 4
    rc.refined_variable = np.array([1.0, 7.5])  # Ti 3+, O 1.5-
    sim.update_variables(xtal, basis, rc)
    number = np.array([.7, .3, 1, 1, 2])
    charge = basis.atomic_number - basis.pc - basis.pv
    assert np.isclose(number @ charge, 0)
    assert np.allclose(charge[2:4], [3, -1.5])
    assert np.isclose(charge[4], -0.75)  # Sr and Ca are neutral here


def test_charge_groups(make):
    """groups of atoms with one charge, the last one balances the others"""
    options = dict(refine_mode='J', atomic_sites=[], scatter_factor_method=4)
    xtal, basis, *_, rc = make(charge_groups=[[0, 1], [2], [3, 4]], **options)
    number = np.array([.7, .3, 1, 1, 2])
    assert list(rc.refined_variable_type) == [52, 52]
    assert np.allclose(rc.refined_variable, 0)
    for _ in range(2):  # the same again changes nothing
        rc.refined_variable = np.array([1.0, 2.0])
        sim.update_variables(xtal, basis, rc)
        charge = basis.atomic_number - basis.pc - basis.pv
        assert np.allclose(charge, [.5, .5, 2, -2.5/3, -2.5/3])
        assert np.isclose(number @ charge, 0)
    # a set of charges without a sum is refined on its own
    xtal, basis, *_, rc = make(charge_groups=[{2: 3, 3: -1, 4: -1}], **options)
    assert rc.neutral_group is None and rc.n_variables == 1
    rc.refined_variable = np.array([0.5])
    sim.update_variables(xtal, basis, rc)
    charge = basis.atomic_number - basis.pc - basis.pv
    assert np.allclose(charge, [0, 0, 1.5, -.5, -.5])
    for wrong, text in (([[2]], "balance"), ([[2, 3], [3, 4]], "one group"),
                        ([[2], [9]], "not exist"), ([{2: 0}], "zero")):
        with pytest.raises(ValueError, match=text):
            make(charge_groups=wrong, **options)


def test_same_kappa(make):
    """one kappa for all atoms of an element"""
    xtal, basis, *_, rc = make(refine_mode='K', atomic_sites=[],
                               scatter_factor_method=4, same_kappa=1)
    assert rc.atom_refine_flag == [0, 1, 2, 3]
    assert st.variable_names(basis, rc)[0][3] == "O kappa"
    rc.refined_variable = np.array([1.0, 1.01, 1.02, 0.97])
    sim.update_variables(xtal, basis, rc)
    assert np.allclose(basis.kappa, [1, 1.01, 1.02, 0.97, 0.97])


@pytest.mark.parametrize("normal", [[1, 0, 0], [5, 1, 0]])
def test_propagation(normal):
    """the Chebyshev series gives the same answer as the eigenvalues"""
    rng = np.random.default_rng(0)
    n, thickness = 25, np.array([300., 900.])
    u = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    potential = 0.002 * (u + u.conj().T) + 0.0001j * np.eye(n)
    s_g = rng.uniform(-0.3, 0.3, (6, n))
    s_g[:, 0] = 0
    m = 1 / np.sqrt(1 + 0.05 * normal[1] * rng.uniform(-.2, .2, (6, n)))
    m[:, 0] = 1
    out = np.arange(5)
    result = sim.propagate(potential, s_g, m, thickness, out)
    for p in range(6):
        a = potential * np.outer(m[p], m[p]) + np.diag(s_g[p] * m[p]**2)
        gamma, vectors = eig(a)
        start = solve(vectors, np.eye(n)[0] / m[p] + 0j)
        psi = m[p][:, None] * (vectors @ (
            start[:, None] * np.exp(1j * np.outer(gamma, thickness))))
        assert np.allclose(result[:, p], np.abs(psi[out].T)**2, atol=2e-5)


def test_thick_crystal():
    """rounding errors do not grow with the thickness"""
    rng = np.random.default_rng(1)
    n = 20
    u = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    potential = 0.002 * (u + u.conj().T) + 0.0006j * np.eye(n)
    s_g = rng.uniform(-0.3, 0.3, (3, n))
    s_g[:, 0] = 0
    result = sim.propagate(potential, s_g, np.ones((3, n)),
                           np.array([1990., 2000.]), np.arange(n))
    for i, t in enumerate((1990., 2000.)):
        for p in range(3):
            psi = expm(1j * (potential + np.diag(s_g[p])) * t)[:, 0]
            assert np.allclose(result[i, p], np.abs(psi)**2, atol=1e-5)


def test_heavy_atoms():
    """strong absorption and a large range of thickness do not overflow"""
    rng = np.random.default_rng(2)
    n, thickness = 20, np.array([700., 0., 2400., 60., 300., 1500.])
    u = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    w = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    absorption = w @ w.conj().T
    absorption *= 0.03 / np.linalg.norm(absorption, 2)
    potential = 0.002 * (u + u.conj().T) + 1j * absorption
    s_g = rng.uniform(-0.3, 0.3, (3, n))
    result = sim.propagate(potential, s_g, np.ones((3, n)), thickness,
                           np.arange(n))
    for i, t in enumerate(thickness):
        for p in range(3):
            psi = expm(1j * (potential + np.diag(s_g[p])) * t)[:, 0]
            assert np.allclose(result[i, p], np.abs(psi)**2, atol=2e-5)


def test_beams_for_each_part(make, monkeypatch):
    """beams chosen for each part of the pattern are better than one list"""
    zone = dict(incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
                x_direction=[1, 0, 0], convergence_angle=0.9,
                min_reflection_pool=300)
    few, many = make(min_strong_beams=80, **zone), \
        make(min_strong_beams=290, **zone)
    for here in (few, many):
        sim.simulate(*here)
    beams = few[4].strong_beam_indices
    assert len(beams) == sim.TILES**2
    assert len(set(map(tuple, beams))) > 1
    common = few[4].common_beams
    assert all(np.array_equal(b[:len(common)], common) for b in beams)
    correct = many[5].lacbed_sim
    error = np.abs(few[5].lacbed_sim - correct).mean()
    monkeypatch.setattr(sim, 'TILES', 1)
    one_list = make(min_strong_beams=80, **zone)
    sim.simulate(*one_list)
    other = np.abs(one_list[5].lacbed_sim - correct).mean()
    print(f"errors {error / correct.mean():.4f} {other / correct.mean():.4f}")
    assert error < 0.5 * other
    # equivalent pixels are in equivalent parts
    for n_pix in (36, 54, 7):
        part = sim.tile_numbers(n_pix).reshape(n_pix, n_pix)
        assert np.all(part[::-1, ::-1] == sim.TILES**2 - 1 - part)


def test_only_needed_pixels(make):
    """leaving out pixels without data does not change the others"""
    here = make()
    sim.simulate(*here)
    cbed = here[5]
    everything = np.copy(cbed.lacbed_sim)
    cbed.needed = np.zeros(everything.shape[1:3], bool)
    cbed.needed[3:20, 10:31] = True
    sim.simulate(*here)
    assert np.allclose(cbed.lacbed_sim[:, cbed.needed],
                       everything[:, cbed.needed], atol=1e-5)
    assert not cbed.lacbed_sim[:, ~cbed.needed].any()


def test_thickness_gradient(make):
    """each pixel has the intensity for its own thickness, and it is refined"""
    wedge = make(thickness_gradient=[30.0, -20.0])
    sim.simulate(*wedge)
    level = make()
    position = sim.pixel_positions(36)
    for pixel in ((0, 0), (0, 35), (20, 7)):
        level[6].thickness = np.array([500 + np.dot(
            [30, -20], position[:, pixel[0], pixel[1]])])
        sim.simulate(*level)
        assert np.allclose(wedge[5].lacbed_sim[0][pixel],
                           level[5].lacbed_sim[0][pixel], atol=1e-4)
    # up and right are positive
    assert position[0, 0, 0] > 0 and position[1, 0, -1] > 0

    settings = dict(refine_mode='HT', image_processing=1, blur_radius=0.7)
    data = simulated_experiment(make, [0.6, 25, -15], noise=1e5, **settings)
    here = make(initial_thickness=525.0, **settings)
    sim.simulate(*here)
    here[5].lacbed_expt_raw = data
    refine(here)
    rc = here[6]
    assert np.allclose(rc.refined_variable[1:], [25, -15], atol=3)
    assert abs(rc.refined_thickness - 530) < 2


def test_fix_along_beam(make):
    """coordinates and vibrations along the beam can be left out"""
    def types(**changes):
        rc = make(refine_mode='BE', atomic_sites=[0, 1, 2, 3, 4],
                  **changes)[6]
        return np.array(rc.refined_variable_type)
    zone = dict(incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
                x_direction=[1, 0, 0])
    assert np.sum(types(**zone) == 20) == 3
    fixed = types(fix_along_beam=1, **zone)
    assert not np.any(fixed == 20) and not np.any(fixed == 25)
    assert np.any(fixed == 23)
    # z is at right angles to this beam
    assert np.sum(types(fix_along_beam=1) == 20) == 3


def test_fix_along_beam_combination(make, monkeypatch):
    """with the beam along [110] neither x nor y is along it, but x + y is"""
    text = CIF[:CIF.index("1 '-x, y, z'")] + "1 'x,y,z'\n2 '-x,-y,z'" \
        + CIF[CIF.index("\nloop_\n_atom_site_label"):]
    text = text.replace("'P 4 m m'", "'P 1 1 2'").replace("number 99", "number 3")
    text = text[:text.index("Sr1 Sr2+")] + "Ti1 Ti4+ 1 a 0 0 0 1 0.4\n" \
        "Pb1 Pb2+ 2 e 0.2 0.3 0.4 1 0.8\n"
    monkeypatch.setitem(globals(), "CIF", text)
    zone = dict(incident_beam_direction=[1, 1, 0], x_direction=[1, -1, 0],
                normal=[1, 1, 0], atomic_sites=[1])
    *_, rc = make(refine_mode='B', **zone)
    assert rc.n_variables == 3
    xtal, basis, *_, rc = make(refine_mode='B', fix_along_beam=1, **zone)
    direct = np.column_stack((xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m))
    assert rc.n_variables == 2
    assert np.allclose((direct @ np.transpose(rc.atom_refine_vec))[2], 0)
    before = basis.atom_position[1].copy()
    rc.refined_variable = rc.refined_variable + [0.01, 0.02]
    sim.update_variables(xtal, basis, rc)
    moved = direct @ (basis.atom_position[1] - before)
    assert abs(moved[2]) < 1e-9 and np.linalg.norm(moved[:2]) > 0.05

    xtal, basis, *_, rc = make(refine_mode='E', fix_along_beam=1, **zone)
    assert list(rc.refined_variable_type) == [23, 25, 27]  # U11, U33 and U13
    # all of the atoms: the polar axis z is across the beam and has to be fixed
    both = dict(zone, atomic_sites=[0, 1])
    *_, rc = make(refine_mode='B', fix_along_beam=1, **both)
    assert rc.n_variables == 2

    # a space group without a polar axis, and an atom that can't move
    text = text.replace("2 '-x,-y,z'", "2 '-x,-y,z'\n3 '-x,-y,-z'\n4 'x,y,-z'").replace(
        "'P 1 1 2'", "'P 1 1 2/m'").replace("number 3", "number 10").replace(
        "Pb1 Pb2+ 2 e", "Pb1 Pb2+ 4 o")
    monkeypatch.setitem(globals(), "CIF", text)
    for mode, n in (('B', 2), ('E', 5)):  # Ti has U11 and U33, Pb also U13
        *_, rc = make(refine_mode=mode, fix_along_beam=1, **both)
        assert rc.n_variables == n


def test_limits_of_uij(make):
    """U_ij can't become a tensor with negative vibrations"""
    here = make(refine_mode='E', atomic_sites=[4])
    basis, rc = here[1], here[6]
    rc.refined_variable_type = np.array([23, 24, 26])
    rc.atom_refine_flag = [4, 4, 4]
    unit = np.eye(3)
    rc.atom_refine_vec = [np.diag(unit[0]), np.diag(unit[1]),
                          np.outer(unit[0], unit[1]) + np.outer(unit[1], unit[0])]
    values = sim.within_limits(basis, rc, [0.01, 0.04, 0.5])
    assert np.allclose(values, [0.01, 0.04, 0.99 * 0.02])
    values = sim.within_limits(basis, rc, [0.01, 0.04, -0.015])
    assert np.allclose(values, [0.01, 0.04, -0.015])


def test_largest_step(make):
    """
    an atom on a symmetric position has no first-order effect, and the noise
    in its derivative must not give an enormous step
    """
    here = make(refine_mode='B', atomic_sites=[2])
    basis, rc = here[1], here[6]
    rc.refined_variable_type = np.array([20, 40])
    rc.refined_variable_scale = np.array([0.0005, 0.05])
    rc.atom_refine_flag, rc.atom_refine_vec = [2, -1], [np.eye(3)[2], None]
    # variables: the coordinate, the angle; thickness; four of the distortion
    matrix = np.diag([1e-6, 100., 1., 1., 1., 1., 1.])
    matrix[0, 1] = matrix[1, 0] = 0.005
    total = np.array([1e-6, 0.1, 0, 0, 0, 0, 0])
    start = np.array([0.52, 0.6])
    longest = []
    for damping in (0, 0.01, 1):
        values, step = sim.limited_step(basis, rc, start, matrix, total, damping)
        assert np.allclose(values - start, step[:2])
        longest.append(abs(step[0]))
        assert longest[-1] <= sim.LARGEST_STEP * 0.0005 * 1.0001
        # the other variable has the best value for this step
        best = (total[1] - matrix[1, 0] * step[0]) / matrix[1, 1] / (1 + damping)
        assert np.isclose(step[1], best)
    assert np.isclose(longest[0], sim.LARGEST_STEP * 0.0005)
    assert longest[0] > longest[1] > longest[2]


def test_refit_with_an_undetermined_variable(make):
    """
    a variable with a very large uncertainty is kept, the others change, and
    a refit that finds nothing better is reported
    """
    settings = dict(refine_mode='BDH', atomic_sites=[2], image_processing=1,
                    blur_radius=0.7, common_scale=1)
    data = simulated_experiment(make, [0.515, 0.5, 0.6], **settings)
    here = make(initial_thickness=535.0, **settings)
    cbed, rc = here[5:]
    sim.simulate(*here)
    cbed.lacbed_expt_raw = data
    sim.start_refinement(here)
    sim.refine_together(here)
    before = np.copy(rc.best_var)
    assert np.allclose(before, [0.515, 0.5, 0.6], atol=0.02)
    assert sim.undetermined(rc, rc.refined_variable_sigma) == []
    rc.absorption_scale = 1.3
    values, *_ = sim.quick_refit(here)
    assert not rc.refit_failed and np.all(values != before)
    rc.refined_variable_sigma[0] = 1.0
    assert sim.undetermined(rc, rc.refined_variable_sigma) == [0]
    values, *_ = sim.quick_refit(here)
    assert not rc.refit_failed
    assert values[0] == before[0] and np.all(values[1:] != before[1:])
    # from a wrong angle, with derivatives of the wrong sign
    rc.absorption_scale = 1.0
    rc.best_var = start = before + [0, 0, 0.003]
    values, *_ = sim.quick_refit(here, cycles=1)
    assert not rc.refit_failed and abs(values[2] - before[2]) < 0.001
    cbed.derivatives = -cbed.derivatives
    values, *_ = sim.quick_refit(here, cycles=1)
    assert rc.refit_failed and np.array_equal(values, start)


def test_symmetry_of_patterns(make):
    """x is up in the image; the crystal has a mirror plane along x"""
    everything = make()
    sim.simulate(*everything)
    bloch, cbed = everything[4], everything[5]
    first = cbed.lacbed_sim[0, :, :, 0]
    assert np.allclose(first, first[:, ::-1], atol=1e-4)
    # 001 satisfies the Bragg condition below the centre
    for j, side in ((1, -1), (2, 1)):
        image = cbed.lacbed_sim[0, :, :, j]
        half = image.shape[0] // 2
        assert np.sign(image[:half].sum() - image[half:].sum()) == side


def test_binning(make):
    """a pattern with 2x2 binning is similar to the average of 4 pixels"""
    a, b = make(), make(image_binning=2)
    sim.simulate(*a)
    sim.simulate(*b)
    full = sim.bin_images(sim.processed_simulation(a[5], a[6], 0), 2)
    binned = sim.processed_simulation(b[5], b[6], 0)
    assert np.all(sim.zncc(full, binned) > 0.99)


def test_log_file(make, tmp_path, capsys):
    """text from before and after the file is opened, also on the screen"""
    everything = make(output_folder=str(tmp_path / "out"))
    log = felix.Log(sys.stdout)
    log.write("before\n")
    log.open(everything[0], everything[6])
    log.write("after \u00c5\n")
    name, folder = sim.output_names(everything[0], everything[6])
    with open(os.path.join(folder, name + "_log.txt"), encoding="utf-8") as f:
        assert f.read() == "before\nafter \u00c5\n"
    log.close()
    assert "before" in capsys.readouterr().out


def test_missing_data(make):
    """missing patterns and pixels without data are not counted"""
    everything = make(refine_mode='C')
    sim.simulate(*everything)
    bloch, cbed, rc = everything[4:]
    cbed.lacbed_expt_raw = np.copy(cbed.lacbed_sim[0])
    cbed.lacbed_expt_raw[:, :, 3] = 0
    cbed.lacbed_expt_raw[:8, :9] = 0
    cbed.g_xy = np.zeros((bloch.n_out, 2))
    sim.prepare_experiment(cbed, rc)
    assert cbed.weight[3] == 0 and not cbed.valid[:8, :9].any()
    assert sim.figure_of_merit(bloch, cbed, rc) < 1e-6


def test_pattern_symmetry(make, monkeypatch):
    """using the symmetry of the patterns changes nothing but the time"""
    a = make(incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
             x_direction=[1, 0, 0])
    sim.simulate(*a)
    n_pix = a[5].lacbed_sim.shape[1]
    pixels = sim.pattern_symmetry(a[0], a[4], n_pix)[0]
    assert len(pixels) < 0.6 * n_pix**2
    fast = np.copy(a[5].lacbed_sim)
    everything = np.arange(n_pix**2)
    monkeypatch.setattr(sim, 'pattern_symmetry', lambda xtal, bloch, n, *_: (
        everything, everything,
        np.tile(np.arange(bloch.n_out), (n**2, 1))))
    sim.simulate(*a)
    assert np.allclose(fast, a[5].lacbed_sim, atol=2e-5)


def test_occupancy_sites(make):
    """occupancies can be refined for some of the atoms only"""
    *_, rc = make(refine_mode='CD', atomic_sites=[0, 1, 2, 3],
                  occupancy_sites=[0, 1])
    occupancy = np.array(rc.refined_variable_type) == 21
    assert occupancy.sum() == 1  # Ca, and Sr has the rest
    assert (~occupancy).sum() == 3


def test_edge_weight(make):
    """less ripple around an atom if the changes fade out"""
    *_, rc = make()
    rows = [dict(g=0.5), dict(g=1.0)]
    rc.map_taper = 0.4
    weight = pot.edge_weight(rc, rows, np.array([0.1, 0.79, 1.0, 1.21]))
    assert np.allclose(weight, [1, 1, 0.5, 0])
    # a narrow peak in one dimension, period 10, from g < 1
    g, x = np.arange(1, 20) / 10, np.linspace(1.5, 5, 400)
    waves = np.cos(2 * np.pi * np.outer(x, g))
    ripple = {}
    for taper in (0.0, 0.4):
        rc.map_taper = taper
        w = pot.edge_weight(rc, rows, g) * ((g <= 1) if taper == 0 else 1)
        image = waves @ w
        ripple[taper] = np.ptp(image) / (w.sum())
    assert ripple[0.4] < 0.6 * ripple[0.0]


def test_select_groups(make):
    """structure factors with little effect are left out"""
    here = make(refine_mode='A', no_of_ugs=8, min_strong_beams=30,
                min_reflection_pool=80, ug_max_sigma=1e6)
    sim.simulate(*here)
    xtal, basis, bloch, cbed, rc = here[0], here[1], here[4], here[5], here[6]
    noise = np.random.default_rng(0).normal(size=cbed.lacbed_sim[0].shape)
    data = cbed.lacbed_sim[0]
    cbed.lacbed_expt_raw = data * (1 + 0.05 * noise) + 1e-9
    sim.start_refinement(here)
    table = st.select_groups(here)
    seen = set(map(tuple, bloch.hkl_indices[bloch.hkl_output].tolist()))
    for row, g in zip(table, pot.choose_groups(xtal, basis, rc)):
        assert np.isfinite(row["effect"])
    used = [r for r in table if r["used"]]
    assert used and all(r["used"] or r["reason"] for r in table)
    assert len(used) == len(xtal.structure_factors)
    assert not used or any(tuple(m) in seen for g in xtal.structure_factors
                           for m in g.members.tolist())
    # a stricter limit leaves fewer
    limit = np.median([r["sigma"] for r in used])
    rc.ug_max_sigma = float(limit)
    sim.start_refinement(here)
    fewer = [r for r in st.select_groups(here) if r["used"]]
    assert 0 < len(fewer) < len(used)
    assert all(r["sigma"] <= limit for r in fewer)


def test_measured_groups(make):
    """a warning for structure factors without a pattern"""
    here = make(refine_mode='A', no_of_ugs=4)
    xtal, bloch, cbed, rc = here[0], here[4], here[5], here[6]
    groups = xtal.structure_factors
    bloch.hkl_indices = np.array([[0, 0, 0]] + [list(g.hkl) for g in groups])
    bloch.hkl_output = np.arange(len(groups))  # the last one is missing
    cbed.weight = np.ones(len(groups))
    assert st.measured_groups(here) == [groups[-1].hkl]
    assert len(rc.warnings) == 1
    bloch.hkl_output = np.arange(len(groups) + 1)
    cbed.weight = np.ones(len(groups) + 1)
    assert st.measured_groups(here) == [] and len(rc.warnings) == 1


def test_combine_results(tmp_path, capsys):
    """results that agree are combined, others are found"""
    rng = np.random.default_rng(3)
    true, folders = np.array([0.25, 4.0, 0.7]), []
    for n in range(4):
        a = rng.normal(size=(4, 4)) * 0.01
        cov = a @ a.T + 1e-6 * np.eye(4)
        x = np.append(true, 1.1) + rng.multivariate_normal(np.zeros(4), cov)
        if n == 3:
            x[1] += 1
        folder = tmp_path / str(n)
        folder.mkdir()
        (folder / "x_result.json").write_text(json.dumps(dict(
            names=["O1 x", "Pb1 B", "Sc1 occupancy", "convergence angle"],
            types=[20, 22, 21, 40], values=x.tolist(), covariance=cov.tolist(),
            figure_of_merit=0.04)))
        folders.append(str(folder))
    names, values, reduced = combine_results.main(folders[:3])
    assert names == ["O1 x", "Pb1 B", "Sc1 occupancy"] and reduced < 3
    assert np.allclose(values, true, atol=0.03)
    assert combine_results.main(folders)[2] > 9
    assert "NOT the same" in capsys.readouterr().out


def test_equal_b(make):
    """two sites with the same B_iso are one variable"""
    xtal, basis, *_, rc = make(refine_mode='D', atomic_sites=[],
                               equal_b=[[2, 3]])
    assert rc.atom_refine_flag == [0, 2, 4]
    rc.refined_variable = np.array([1.0, 2.0, 3.0])
    sim.update_variables(xtal, basis, rc)
    assert np.allclose(px.equivalent_b(xtal, basis.u_aniso), [1, 1, 2, 2, 3])
    try:
        xtal, basis, *_, rc = make(refine_mode='E', atomic_sites=[],
                                   equal_b=[[2, 3]])
    except ValueError as error:  # different site symmetry
        assert "different symmetry" in str(error)
    else:
        assert 3 not in rc.atom_refine_flag and 2 in rc.atom_refine_flag
        rc.refined_variable = 0.01 + 0.001 * np.arange(rc.n_variables)
        sim.update_variables(xtal, basis, rc)
        assert np.array_equal(basis.u_aniso[2], basis.u_aniso[3])


def test_enough_beams(make):
    """a warning if more beams change the simulation"""
    zone = dict(incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
                x_direction=[1, 0, 0], convergence_angle=0.9, refine_mode='D',
                final_thickness=0.0)
    differences = []
    for strong, pool in ((25, 60), (150, 300)):
        here = make(min_strong_beams=strong, min_reflection_pool=pool, **zone)
        sim.simulate(*here)
        bloch, cbed, rc = here[4:]
        cbed.lacbed_expt_raw = np.copy(cbed.lacbed_sim[0]) + 1e-9
        differences.append(st.enough_beams(here))
        assert (rc.min_strong_beams, rc.min_reflection_pool) == (strong, pool)
        assert len(rc.warnings) == (strong == 25)
    assert differences[1] < 0.003 < differences[0]
    # or it uses more
    here = make(min_strong_beams=25, min_reflection_pool=60, auto_beams=1, **zone)
    sim.simulate(*here)
    bloch, cbed, rc = here[4:]
    cbed.lacbed_expt_raw = np.copy(cbed.lacbed_sim[0]) + 1e-9
    assert st.enough_beams(here) < 0.003
    assert rc.min_strong_beams > 25 and rc.min_reflection_pool > 60
    assert not rc.warnings


def test_two_fold_test(make, capsys):
    """too few beams are found, and nothing is changed by the test"""
    zone = dict(incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
                x_direction=[1, 0, 0], convergence_angle=0.9, refine_mode='D',
                final_thickness=0.0)
    worst = []
    for strong, pool in ((25, 60), (150, 300)):
        here = make(min_strong_beams=strong, min_reflection_pool=pool, **zone)
        sim.simulate(*here)
        bloch, cbed, rc = here[4:]
        # the intensities at the pixels are those of the simulation
        n = cbed.lacbed_sim.shape[1]
        edge = 2 * np.pi * rc.convergence_angle
        up, right = edge * sim.pixel_positions(n)
        k = np.column_stack((up.ravel(), right.ravel()))[::7]
        assert np.allclose(
            sim.intensities_at(here, k, rc.thickness[0]),
            cbed.lacbed_sim[0].reshape(n * n, -1)[::7], atol=1e-5)
        before, n_beams = np.copy(cbed.lacbed_sim), bloch.n_beams
        rc.refined_thickness = rc.thickness[0]
        worst.append(np.nanmax(st.two_fold_test(here)[:, 0]))
        assert np.array_equal(before, cbed.lacbed_sim)
        assert (bloch.n_beams, rc.min_strong_beams) == (n_beams, strong)
        assert len(rc.warnings) == (strong == 25)
    assert worst[1] < 0.01 < worst[0]
    assert "There are enough beams" in capsys.readouterr().out


def test_equivalents_along_beam(make, monkeypatch):
    """a move along the beam counts if equivalent atoms move across it"""
    cubic = "\n".join(f"{n+1} '{t}'" for n, t in enumerate(
        ("x,y,z", "y,z,x", "z,x,y", "-x,-y,z", "-y,-z,x", "-z,-x,y",
         "x,-y,-z", "y,-z,-x", "z,-x,-y", "-x,y,-z", "-y,z,-x", "-z,x,-y")))
    text = CIF[:CIF.index("1 '-x, y, z'")] + cubic + CIF[CIF.index("\nloop_\n_atom_site_label"):]
    text = text.replace("_cell_length_c 4.05", "_cell_length_c 3.95").replace(
        "'P 4 m m'", "'P 2 3'").replace("number 99", "number 195")
    text = text[:text.index("Sr1 Sr2+")] + "Ti1 Ti4+ 1 a 0 0 0 1 0.4\n" \
        "Pb1 Pb2+ 4 e 0.53 0.53 0.53 0.25 0.8\n"
    monkeypatch.setitem(globals(), "CIF", text)
    zone = dict(incident_beam_direction=[1, 1, 1], x_direction=[1, -1, 0],
                normal=[1, 1, 1], atomic_sites=[1], fix_along_beam=1)
    *_, rc = make(refine_mode='BD', **zone)
    assert list(rc.refined_variable_type) == [20, 22]
    *_, rc = make(refine_mode='E', **zone)
    assert rc.n_variables == 2  # U11 and U12
    # with one atom, z of a tetragonal crystal along the beam is still fixed
    monkeypatch.undo()
    *_, rc = make(refine_mode='BD', atomic_sites=[0, 2],
                  incident_beam_direction=[0, 0, 1], x_direction=[1, 0, 0],
                  normal=[0, 0, 1], fix_along_beam=1)
    assert 20 not in rc.refined_variable_type


def test_exchange(make, monkeypatch):
    """cations change places and the composition stays the same"""
    text = CIF.replace("1 b 0.5 0.5 0.52 1 0.4", "1 b 0.5 0.5 0.52 0.2 0.4") \
        + "Ti2 Ti4+ 2 c 0.5 0 0.55 0.3 0.8\nMg2 Mg2+ 2 c 0.5 0 0.55 0.7 0.8\n" \
        + "Mg1 Mg2+ 1 b 0.5 0.5 0.52 0.8 0.4\n"
    text = text.replace("O2 O2- 2 c 0.5 0 0.55 1 0.8\n", "")
    monkeypatch.setitem(globals(), "CIF", text)
    xtal, basis, *_, rc = make(refine_mode='C', atomic_sites=[],
                               occupancy_sites=[2, 4, 5, 6],
                               exchange_sites=[[2, 4]])
    assert basis.atom_label[2:] == ["Ti1", "O1", "Ti2", "Mg2", "Mg1"]
    assert rc.atom_refine_flag == [2]  # one variable for four occupancies
    assert np.array_equal(rc.exchange[0][1], [4, 5])
    rc.refined_variable = np.array([0.4])
    sim.update_variables(xtal, basis, rc)
    assert np.allclose(basis.occupancy[[2, 6, 4, 5]], [0.4, 0.6, 0.2, 0.8])
    # there are only 0.8 Ti in the cell
    assert np.allclose(sim.within_limits(basis, rc, [0.9]), 0.8)
    rc.covariance, rc.refined_variable_sigma = np.eye(1) * 1e-4, np.array([.01])
    with pytest.raises(ValueError):
        make(refine_mode='C', atomic_sites=[], exchange_sites=[[2, 3]])


def test_background(make):
    """a smooth background in the data has no effect with background_order"""
    here = make(refine_mode='H')
    sim.simulate(*here)
    bloch, cbed, rc = here[4:]
    cbed.g_xy = np.zeros((bloch.n_out, 2))
    image = cbed.lacbed_sim[0]
    x = np.linspace(-1, 1, len(image))
    y, x = np.meshgrid(x, x, indexing='ij')
    smooth = image.std(axis=(0, 1)) * (2 + x - y + 3*x*y + 2*x**2)[..., None]
    other = np.roll(image, 1, axis=0)
    for common in (0, 1):
        rc.common_scale = common
        cbed.lacbed_expt_raw = 700 * (image + smooth)
        rc.background_order = 0
        sim.prepare_experiment(cbed, rc)
        assert sim.mismatch(cbed, rc, image).min() > 0.05
        rc.background_order = 2
        sim.prepare_experiment(cbed, rc)
        assert np.isclose(sim.one_scale(cbed, image), 700)
        assert sim.mismatch(cbed, rc, image).max() < 1e-6
        # derivatives of the figure of merit agree with the equations
        cbed.lacbed_expt_raw = 700 * (image + smooth + 0.1 * other)
        sim.prepare_experiment(cbed, rc)
        _, vector = sim.normal_equations(cbed, rc, image, [other])
        foms = [cbed.weight @ sim.mismatch(cbed, rc, image + d * other)
                for d in (-1e-4, 1e-4)]
        assert np.isclose((foms[0] - foms[1]) / 2e-4, vector.sum(axis=0)[0],
                          rtol=1e-2)


def test_common_scale(make):
    """with one scale for all patterns a wrong relative intensity counts"""
    everything = make(refine_mode='C', common_scale=1)
    sim.simulate(*everything)
    bloch, cbed, rc = everything[4:]
    cbed.g_xy = np.zeros((bloch.n_out, 2))
    image = cbed.lacbed_sim[0]
    background = np.arange(bloch.n_out)
    cbed.lacbed_expt_raw = 700 * image + background
    sim.prepare_experiment(cbed, rc)
    assert np.isclose(sim.one_scale(cbed, image), 700)
    assert sim.mismatch(cbed, rc, image).max() < 1e-6
    cbed.lacbed_expt_raw = image * np.where(background == 2, 800, 700)
    sim.prepare_experiment(cbed, rc)
    assert sim.mismatch(cbed, rc, image)[2] > 0.004
    rc.common_scale = 0
    assert sim.mismatch(cbed, rc, image)[2] < 1e-6
    # derivatives of the figure of merit agree with the equations
    rc.common_scale = 1
    other = np.roll(image, 1, axis=0)
    _, vector = sim.normal_equations(cbed, rc, image, [other])
    foms = [cbed.weight @ sim.mismatch(cbed, rc, image + d * other)
            for d in (-1e-4, 1e-4)]
    assert np.isclose((foms[0] - foms[1]) / 2e-4, vector.sum(axis=0)[0],
                      rtol=1e-2)


@pytest.mark.parametrize("common", (0, 1))
def test_refinement(make, common):
    """
    recovers the occupancy, a coordinate and the thickness from patterns
    with noise and a distortion
    """
    truth = make(refine_mode='BC', atomic_sites=[0, 2],
                 initial_thickness=530.0, image_processing=1, blur_radius=0.7)
    xtal, basis, cell, hkl, bloch, cbed, rc = truth
    # the variables are z of Sr, z of Ti, occupancies of Sr and Ti
    correct = np.array([0.0, 0.512, 0.55, 1.0])
    rc.refined_variable = correct
    sim.update_variables(xtal, basis, rc)
    sim.simulate(*truth)
    clean = sim.processed_simulation(cbed, rc, 0)
    y, x = np.meshgrid(*[np.linspace(-1, 1, 36)] * 2, indexing='ij')
    u = np.array([0.3 + 0.4 * x * y, 0.4 * y**2 - 0.2])
    data = np.stack([sim.move(clean[:, :, j], u)
                     for j in range(clean.shape[2])], axis=2)
    data = np.random.default_rng(1).poisson(
        np.maximum(data, 0) * 2e4 + 10).astype(float)

    everything = make(refine_mode='BC', atomic_sites=[0, 2],
                      initial_thickness=440.0, final_thickness=621.0,
                      image_processing=1, blur_radius=0.7,
                      common_scale=common)
    rc = everything[6]
    sim.simulate(*everything)
    everything[5].lacbed_expt_raw = data
    refine(everything)
    error = np.abs(rc.refined_variable - correct)
    assert np.all(error < [0.0015, 0.0015, 0.03, 0.02])
    assert abs(rc.thickness[rc.best_t] - 530) < 4


def test_uij_is_a_tensor():
    """isotropic displacements stay isotropic in a triclinic cell"""
    xtal, cell, rc = pc.Crystal(), pc.Cell(), pc.RunControl()
    xtal.cell_a, xtal.cell_b, xtal.cell_c = 5.0, 6.0, 7.0
    xtal.cell_alpha, xtal.cell_beta, xtal.cell_gamma = 1.4, 1.8, 1.9
    rc.incident_beam_direction = rc.normal = np.array([0., 0, 1])
    rc.x_direction, rc.debug, rc.iter_count = np.array([1., 0, 0]), 0, 0
    px.reference_frames(xtal, cell, rc)
    cell.atom_position = np.zeros((1, 3))
    cell.u_aniso = px.isotropic_u(xtal, 0.01)[None]
    px.update_coordinates(xtal, cell)
    assert np.allclose(cell.u_aniso_m[0], 0.01 * np.eye(3))
    assert abs(np.linalg.det(xtal.t_mat_o2m) - 1) < 1e-9


def simulated_experiment(make, correct, noise=2e4, **changes):
    """patterns with noise, for the values correct of the variables"""
    truth = make(initial_thickness=530.0, **changes)
    xtal, basis, cell, hkl, bloch, cbed, rc = truth
    rc.refined_variable = np.array(correct)
    sim.update_variables(xtal, basis, rc)
    sim.simulate(*truth)
    return np.random.default_rng(1).poisson(np.maximum(
        sim.processed_simulation(cbed, rc, 0), 0) * noise + 10).astype(float)


SETTINGS = dict(refine_mode='BCH', atomic_sites=[0, 2], image_processing=1,
                blur_radius=0.7, common_scale=1)


def test_derivatives_of_the_figure_of_merit(make):
    """
    agree with numerical ones, away from the minimum.  (With large steps the
    one for the convergence angle can have the wrong sign.)
    """
    data = simulated_experiment(make, [0, 0.512, 0.6, 1, 0.6], **SETTINGS)
    here = make(initial_thickness=533.0, **SETTINGS)
    cbed, rc = here[5:]
    sim.simulate(*here)
    cbed.lacbed_expt_raw = data
    sim.start_refinement(here)
    cbed.distortion = shape = np.zeros_like(cbed.distortion)
    values = np.array([0.001, 0.513, 0.62, 0.98, 0.601])

    def cost(x):
        s = sim.simulate_at(here, x, 533.0)
        return sim.misfit(cbed, rc, s[1], shape), s
    (_, moved, _), sims = cost(values)
    raw = sim.find_derivatives(here, values, 533.0, sims[1])
    total = sim.equations(cbed, rc, moved, raw, shape)[1]
    for i, d in enumerate((1e-4, 1e-4, 1e-3, -1e-3, 1e-4)):
        x = np.copy(values)
        x[i] += d
        y = 2 * values - x
        if np.any(sim.within_limits(here[1], rc, y) != y):
            continue
        slope = (cost(x)[0][0] - cost(y)[0][0]) / (2 * d)
        assert np.isclose(-total[i], slope, rtol=0.05), i


def test_distortion_with_a_convergence_angle(make):
    """
    only the magnification is left out when the convergence angle is refined,
    so a rotated and stretched pattern doesn't change the result
    """
    settings = {**SETTINGS, 'refine_mode': 'BH', 'distortion_sigma': 10.}
    correct = [0, 0.512, 0.6]
    data = simulated_experiment(make, correct, **settings)
    y, x = np.meshgrid(*[np.linspace(-1, 1, data.shape[0])] * 2, indexing='ij')
    u = np.array([0.4*x + 0.3*y, -0.4*y - 0.3*x])
    data = np.stack([sim.move(data[:, :, j], u)
                     for j in range(data.shape[2])], axis=2)
    here = make(initial_thickness=533.0, **settings)
    cbed, rc = here[5:]
    sim.simulate(*here)
    cbed.lacbed_expt_raw = data
    sim.start_refinement(here)
    n = len(cbed.distortion)
    assert n == 2 * len(cbed.terms) + 4 - 1
    # no combination contains the magnification, and all are independent
    cbed.g_xy, g_xy = np.zeros_like(cbed.g_xy), cbed.g_xy
    for k in range(n):
        v = sim.displacement(cbed, np.eye(n)[k], 0)
        assert abs(np.sum(v[0] * y + v[1] * x)) < 1e-8 * v[0].size
    cbed.g_xy = g_xy
    assert np.allclose(cbed.allowed.T @ cbed.allowed, np.eye(n))
    sim.refine_together(here)
    assert np.allclose(rc.best_var, correct, atol=0.003)
    found = sim.displacement(cbed, rc.best_distortion, 0)
    assert np.sum(found * u) / np.sum(u * u) > 0.9
    # and all of it with fixed angles, or with a lattice parameter
    for types, size in (([20], 24), ([20, 30], 16), ([40, 30], 16), ([41], 23)):
        rc.refined_variable_type = np.array(types)
        cbed.distortion = None
        sim.set_distortion_terms(cbed, rc)
        assert len(cbed.distortion) == size


def test_undistort():
    """is the opposite of move, and keeps the pixels without data"""
    y, x = np.meshgrid(*[np.linspace(-1, 1, 80)] * 2, indexing='ij')
    image = 5 + np.sin(7*x + 3*y) * np.cos(5*y)
    u = np.array([1.5*x*y + 0.8, 2*y**2 - 1.2*x])
    moved = sim.move(image, u)
    back = corrected.undistort(moved, u)
    assert np.abs(back - image)[6:-6, 6:-6].max() < 0.01
    assert np.abs(moved - image)[6:-6, 6:-6].max() > 0.3
    moved[30:40, :20] = 0
    gap = corrected.undistort(moved, u)
    # also empty at the edges, where nothing was measured
    lost = np.count_nonzero(gap == 0) - np.count_nonzero(back == 0)
    assert 150 < lost < 300
    use = gap != 0
    use[:6] = use[-6:] = use[:, :6] = use[:, -6:] = False
    assert np.abs(gap - image)[use].max() < 0.2
    assert np.all(corrected.undistort(np.zeros((9, 9)), u[:, :9, :9]) == 0)


def test_corrected_patterns(make, tmp_path):
    """a known distortion is taken out of the measured patterns"""
    settings = {**SETTINGS, 'refine_mode': 'B', 'distortion_sigma': 10.,
                'save_corrected': 1}
    data = simulated_experiment(make, [0, 0.512], noise=1e6, **settings)
    y, x = np.meshgrid(*[np.linspace(-1, 1, data.shape[0])] * 2, indexing='ij')
    u = np.array([0.8*x + 0.5*y*x, -0.6*y + 0.5*x**2])
    measured = np.stack([sim.move(data[:, :, j], u)
                         for j in range(data.shape[2])], axis=2)
    measured[:12, :12, 1] = 0
    here = make(initial_thickness=533.0, **settings)
    bloch, cbed, rc = here[4:]
    sim.simulate(*here)
    cbed.lacbed_expt_raw = np.copy(measured)
    refine(here)
    before = (np.copy(rc.best_var), np.copy(cbed.distortion), cbed.lacbed_expt,
              cbed.valid, np.copy(cbed.weight), np.copy(rc.fom_array))
    folder = corrected.write_corrected(here)
    # nothing else changes
    after = (rc.best_var, cbed.distortion, cbed.lacbed_expt, cbed.valid,
             cbed.weight, rc.fom_array)
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert np.array_equal(cbed.lacbed_expt_raw, measured)
    name = sim.output_names(here[0], rc)[0]
    for kind, expected in (("corrected", None), ("measured", measured)):
        with Image.open(os.path.join(folder, f"{name}_{kind}.tif")) as f:
            assert f.n_frames == bloch.n_out
            pages = []
            for j in range(f.n_frames):
                f.seek(j)
                pages.append(np.array(f))
        pages = np.stack(pages, axis=2)
        if expected is not None:
            assert np.allclose(pages, expected)
    assert np.all(pages[:10, :10, 1] == 0)
    with Image.open(os.path.join(folder, f"{name}_corrected.tif")) as f:
        for j in range(bloch.n_out):
            f.seek(j)
            page, inside = np.array(f), np.s_[4:-4, 4:-4]
            ok = page[inside] != 0
            size = data[:, :, j].std()
            error = (page - data[:, :, j])[inside][ok].std() / size
            old = (measured[:, :, j] - data[:, :, j])[inside][ok].std() / size
            assert error < 0.35 * old, j
    with open(os.path.join(folder, f"{name}_corrected.txt"), encoding="utf-8") as f:
        text = f.read()
    first, second = map(float, re.search(
        r"([\d.]+)% before the correction, ([\d.]+)% after", text).groups())
    assert second < 0.2 * first and "***" not in text
    assert os.path.exists(os.path.join(folder, f"{name}_fit.pdf"))
    # without a distortion in the refinement there is nothing to correct
    rc.correlation_type = 1
    assert corrected.write_corrected(here) is None


def test_no_distortion_by_mistake(make):
    """distortion_sigma = 0 is refused, correlation_type 1 is for that"""
    with pytest.raises(ValueError, match="correlation_type 1"):
        make(refine_mode='B', distortion_sigma=0.)
    make(refine_mode='B', distortion_sigma=0., correlation_type=1)


def test_stages_checks_and_report(make, tmp_path, monkeypatch):
    """a whole refinement as in felixrefine.py, with every check"""
    correct = [0, 0.512, 0.6, 0.6]
    settings = {**SETTINGS, 'occupancy_sites': [0, 1], 'atomic_sites': [0, 2]}
    data = simulated_experiment(make, correct, **settings)
    e = make(initial_thickness=440.0, final_thickness=621.0, plot=0,
             refine_stages=['BH', 'BCH'], checks=list(st.CHECKS),
             data_symmetry=1, output_folder=str(tmp_path / "out"), **settings)
    xtal, basis, cell, hkl, bloch, cbed, rc = e
    monkeypatch.chdir(tmp_path)
    scan = np.copy(rc.thickness)
    sim.simulate(*e)
    cbed.lacbed_expt_raw = data
    first, last = st.run_stages(e)
    assert len(first.keys) + 1 == len(last.keys)
    assert last.gain > 2 * last.gain_error and last.better >= 5
    st.keep_result(rc)
    k = list(rc.refined_variable_type).index(21)
    occupancy = np.copy(basis.occupancy)
    assert abs(occupancy[1] - 0.4) < 0.03 or abs(occupancy[1] - 0.6) < 0.03
    with st.unchanged(e):
        results = st.run_checks(e)
    assert np.array_equal(basis.occupancy, occupancy)
    assert {r["kind"] for r in results} == set(st.CHECKS)
    for r in results:
        if r["kind"] == "start":  # finds the same answer
            assert np.all(np.abs(r["change"]) < 1), r
        if r["kind"] == "profile":
            assert r["worse"] > 0 and abs(r["change"][k]) > 1.5
    # the data were made with 70 beams and are not the same with 105
    assert any("needs more beams" in text for text in rc.warnings)
    rc.check_results = results
    st.compare_symmetry(xtal, rc)  # there are mirrors in this crystal
    assert any("symmetry" in text for text in rc.warnings)
    sim.compare_thickness(e, scan)
    thickness, foms = rc.thickness_final
    assert foms.shape == (len(thickness), bloch.n_out)
    # the refined thickness is best, and all patterns are in the table
    assert thickness[np.argmin(foms @ cbed.weight)] == rc.refined_thickness
    name, folder = sim.output_names(xtal, rc)
    table = np.loadtxt(os.path.join(folder, name + "_thickness.txt"), skiprows=2)
    assert table.shape == (len(thickness), 2 + np.count_nonzero(cbed.weight))
    assert np.allclose(table[:, 1], 100 * foms @ cbed.weight, atol=1e-4)
    assert os.path.exists(os.path.join(folder, name + "_thickness.png"))
    sim.final_simulation(e, scan)
    path = report.write_report(e, 1.0)
    assert open(path, "rb").read(4) == b"%PDF" and os.path.getsize(path) > 5e4
    # figures: each pattern with its centre is in one family
    chosen = np.flatnonzero(figures.with_centre(bloch, cbed, rc))
    groups = figures.families(e, chosen)
    assert sorted(j for s in groups for j in s) == list(chosen)
    for s in groups:  # the same length, and the same figure for the simulation
        g = np.linalg.norm(bloch.g_pool[bloch.hkl_output][s], axis=1)
        assert np.allclose(g, g[0], atol=1e-3)
    # the difference in the figure is the misfit, also with a free background
    for order in (0, 2):
        rc.background_order = order
        sim.figure_of_merit(bloch, cbed, rc)
        expt, fit = figures.fraction_of_beam(cbed, rc, True)
        for j in chosen:
            ok = cbed.valid[:, :, j]
            d = (expt - fit)[:, :, j][ok]
            p = sim.without_background(cbed, expt[:, :, j][ok], j)
            assert np.isclose(d @ d / (2 * p @ p), rc.fom_array[rc.best_t, j],
                              rtol=0.1, atol=2e-4)
    rc.background_order = 0
    files = figures.write_figures(e)
    assert len(files) == 4 and all(os.path.getsize(x) > 1e4 for x in files)


@pytest.mark.parametrize("wrong", (False, True))
def test_wrong_indices_are_found(make, monkeypatch, wrong):
    """the sign of l of a polar crystal can only come from the intensities"""
    data = simulated_experiment(make, [0.512, 0.6], refine_mode='BH',
                                atomic_sites=[2])
    e = make(refine_mode='BH', atomic_sites=[2], initial_thickness=450.0,
             final_thickness=600.0)
    xtal, basis, cell, hkl, bloch, cbed, rc = e
    sim.simulate(*e)
    images = {}
    for j, g in enumerate(bloch.hkl_indices[bloch.hkl_output]):
        for sign in (1, -1):  # the crystal has a mirror, k = -k
            image = data[:, :, j] if sign == 1 else data[:, ::-1, j]
            h, k, l = int(g[0]), sign * int(g[1]), int(g[2])
            if wrong:  # l is up in the images
                image, l = image[::-1], -l
            images.setdefault((h, k, l), image)
    monkeypatch.setattr(sim, "find_experiment", lambda rc: {g: g for g in images})
    monkeypatch.setattr(px, "read_dm3", lambda g, *_: images[g])
    sim.load_experiment(bloch, cbed, rc)
    rows = st.test_indexing(e)
    # a and c are nearly the same, so they could also be the other way round
    # (the right ones don't have enough patterns for the others)
    assert [r["used"] for r in rows] == ([False, True, False, False]
                                         if wrong else [True])
    assert min(r["misfit"] for r in rows) < 0.05


def structure(number_or_name, cell, atoms):
    """a crystal with these atoms, (atomic number, position, B)"""
    xtal, basis, rc = crystal(*cell), pc.Basis(), pc.RunControl()
    position = np.array([a[1] for a in atoms], dtype=float)
    symmetry(xtal, number_or_name, atoms=position)
    rc.incident_beam_direction = rc.normal = np.array([1., -1, 0])
    rc.x_direction, rc.debug, rc.iter_count = np.array([0., 0, 1]), 0, 0
    rc.scatter_factor_method = rc.plot = 0
    px.reference_frames(xtal, pc.Cell(), rc)
    n = basis.n_atoms = len(atoms)
    basis.atomic_number = np.array([a[0] for a in atoms])
    basis.atom_label = basis.atom_name = [f"X{k}" for k in range(n)]
    basis.atom_position, basis.occupancy = position, np.ones(n)
    basis.mult_occ = np.arange(n)
    basis.u_aniso = np.array([px.isotropic_u(xtal, a[2] / (8 * np.pi**2))
                              for a in atoms])
    return xtal, basis, rc


@pytest.mark.parametrize("name, cell", [
    ("R 3 c", (5.15, 5.15, 13.86, 90, 90, 120)), ("P n m a", (5.4, 7.6, 5.4)),
    ("P 41 21 2", (5, 5, 7)), ("P 21/c", (5, 6, 7, 90, 100, 90)),
    ("F d -3 m:1", (5.4, 5.4, 5.4)), ("P 1", (4, 5, 6, 80, 95, 100))])
def test_equivalent_structure_factors(name, cell):
    """equivalent reflections, with phases, compared with the sum over atoms"""
    xtal, basis, rc = structure(name, cell, [
        (41, (0.02, 0.05, 0.03), 0.4), (8, (0.11, 0.33, 0.07), 0.7)])
    hkl = pot.reflections(xtal, 2 * np.pi * 0.7)
    v = pot.coefficients(xtal, basis, rc, hkl)
    groups = pot.unique_groups(xtal, hkl)
    found = [tuple(g) for group in groups for g in group.members]
    assert len(found) == len(set(found))
    # whatever is not in a group is forbidden
    rest = [k for k, g in enumerate(hkl) if tuple(g) not in set(found)]
    assert np.abs(v[rest]).max(initial=0) < 1e-6 * np.abs(v).max()
    place = {tuple(g): x for g, x in zip(hkl, v)}
    for group in groups:
        value = place[group.hkl]
        group.amplitude, group.phase = abs(value), np.degrees(np.angle(value))
    assert np.allclose(pot.apply_groups(groups, hkl, np.zeros_like(v), 1), v,
                       atol=1e-6 * np.abs(v).max())
    # inversion, or a 2-fold axis or mirror for some, fixes the phases
    if name in ("P 1", "P n m a", "P 21/c"):
        assert all(g.fixed_phase == (name != "P 1") for g in groups)


def test_phase_of_an_absent_reflection():
    """222 of diamond is zero for spherical atoms, the symmetry sets its phase"""
    xtal, basis, rc = structure("F d -3 m:1", (3.567,) * 3, [(6, (0, 0, 0), 0.14)])
    rc.ug_list = [[1, 1, 1], [2, 2, 2], [2, 2, 0]]
    groups = pot.choose_groups(xtal, basis, rc)
    assert groups[1].hkl == (2, 2, 2) and groups[1].amplitude == 0
    assert abs(abs(groups[1].phase) - 90) < 1e-6  # 1/8 1/8 1/8 is a centre
    for g in (groups[0], groups[2]):  # the others are as the symmetry says
        turn = (g.phase - g.allowed_phase) / 180
        assert g.amplitude > 1 and abs(turn - round(turn)) < 1e-6
    # electrons in the middle of each bond
    for a in (0.3, -0.3):
        groups[1].amplitude = a
        hkl = groups[1].members
        v = pot.apply_groups(groups, hkl, np.zeros(len(hkl), complex), 1)
        assert np.allclose(np.conj(v), [v[hkl.tolist().index((-g).tolist())]
                                        for g in hkl])
        xtal.structure_factors = groups
        rc.refined_variable_type = np.array([10, 10, 10])
        rc.atom_refine_vec, rc.n_variables = [0, 1, 2], 3
        rc.refined_variable_sigma, rc.covariance = np.full(3, 0.01), np.eye(3)
        row = pot.compare((xtal, basis, None, None, None, None, rc))[1]
        assert np.isclose(row["value"], a * np.exp(1j * np.radians(groups[1].phase)))


def test_potential_maps(tmp_path):
    """the map in three dimensions and the projection are of the same thing"""
    xtal, basis, rc = structure("R 3 c", (5.15, 5.15, 13.86, 90, 90, 120), [
        (41, (0, 0, 0), 0.6), (8, (0.05, 0.34, 0.063), 0.8)])
    hkl = pot.reflections(xtal, 2 * np.pi * 1.5)
    v = pot.coefficients(xtal, basis, rc, hkl)
    path = tmp_path / "map.xplor"
    values = pot.write_xplor(path, xtal, hkl, v, "test")
    assert np.argmax(values) == 0 and values.max() > 300  # Nb at 0, 0, 0
    lines = path.read_text().split("\n")
    n = values.shape
    assert [int(x) for x in lines[3].split()] == [
        x for k in n for x in (k, 0, k - 1)]
    assert np.isclose(float(lines[7][:12]), values[0, 0, 0], rtol=1e-4)
    # a point in the cell, by hand
    r = np.array([5, 9, 21]) / n
    assert np.isclose(np.sum(v * np.exp(2j * np.pi * hkl @ r)).real,
                      values[5, 9, 21])
    # mean of the map along the beam, a line of points
    axes = np.array([xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m])
    line = r + np.linspace(0, 1, 200, endpoint=False)[:, None] * [1, -1, 0]
    mean = np.sum(v * np.exp(2j * np.pi * line @ hkl.T)).real / 200
    x, y, _ = r @ axes
    assert np.isclose(pot.projection(xtal, hkl, v, np.array([x]),
                                     np.array([y]))[0], mean)
    # Poisson: the density of a charge distribution exp(-g^2/4a) of one
    # electron has V_g = -e/(eps0 g^2 volume)
    g2 = np.sum((hkl @ np.array([xtal.ar_vec_m, xtal.br_vec_m,
                                 xtal.cr_vec_m]))**2, axis=1)
    one = -180.951 / g2  # e / eps0, volt Angstrom
    assert np.allclose(pot.electron_density(xtal, hkl, one), 1, rtol=1e-4)


def test_structure_factor_refinement(make, tmp_path):
    """
    recovers amplitudes and phases that are not those of the structure, and
    leaves the pattern as it is if they are
    """
    settings = dict(refine_mode='A', no_of_ugs=5, image_processing=1,
                    blur_radius=0.7, common_scale=1, refine_stages=[])
    plain = make(**settings)
    groups, plain[0].structure_factors = plain[0].structure_factors, []
    sim.simulate(*plain)
    before = np.copy(plain[4].ug_matrix)
    plain[0].structure_factors = groups
    sim.simulate(*plain)
    assert np.allclose(plain[4].ug_matrix, before, atol=1e-7)

    start = make(initial_thickness=530.0, **settings)
    xtal, basis, rc = start[0], start[1], start[6]
    names, _ = st.variable_names(basis, rc)
    amplitude = rc.refined_variable_type == 10
    assert amplitude.sum() == 5 and 0 < (~amplitude).sum() < 5
    change = np.where(amplitude, 0.05, 3.0) * np.resize([1, -1, 1], len(names))
    correct = rc.refined_variable + change
    # with more noise the limits below are only 2-3 standard deviations
    data = simulated_experiment(make, correct, noise=2e5, **settings)
    e = make(initial_thickness=533.0, output_folder=str(tmp_path / "out"),
             **settings)
    xtal, basis, cell, hkl, bloch, cbed, rc = e
    sim.simulate(*e)
    cbed.lacbed_expt_raw = data
    st.run_stages(e)
    error = np.abs(rc.best_var - correct)
    assert np.all(error < 0.2 * np.abs(change)), (names, error)
    assert np.all(error < 5 * rc.refined_variable_sigma)
    rows = pot.save_maps(e)
    files = os.listdir(tmp_path / "out" / os.listdir(tmp_path / "out")[0])
    assert sum(f.endswith(".xplor") for f in files) == 4
    # the outer structure factors were changed on purpose
    assert any("outermost" in w for w in rc.warnings)
    # the whole potential goes on until it is negligible, or the limit
    full_hkl, full, limit = pot.full_potential(e, rows)
    g = np.linalg.norm(full_hkl @ np.array(
        [xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m]), axis=1) / (2 * np.pi)
    assert limit == 4 or np.abs(full[g > 0.9 * limit]).max() \
        < 0.003 * np.abs(full).max()
    assert limit > max(r["g"] for r in rows)
    x, y = np.meshgrid(np.linspace(0, 4, 9), np.linspace(0, 4, 8))
    size = pot.map_uncertainty(e, rows, x, y)
    everything, refined, model, _ = pot.all_reflections(e, rows)
    image = pot.projection(xtal, everything, refined - model, x, y)
    assert np.abs(image).max() > 5 * size.mean() > 0


def test_total_occupancy(make, tmp_path, capsys):
    """more than one atom on a site gives a warning"""
    make()
    assert "total occupancy" not in capsys.readouterr().out
    text = (tmp_path / "felix.cif").read_text()
    (tmp_path / "felix.cif").write_text(text.replace("0 0 0 0.3 0.6", "0 0 0 0.35 0.6"))
    felix.read_inputs(str(tmp_path))
    assert "total occupancy of 1.05" in capsys.readouterr().out


def test_documentation_lists_every_function():
    folder = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(folder, "docs", "code.md"), encoding="utf-8") as f:
        documented = f.read()
    files = ["felixrefine.py"] + [os.path.join("pylix_modules", f) for f in os.listdir(
        os.path.join(folder, "pylix_modules")) if f.endswith(".py")]
    for name in files:
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for found in re.findall(r"^(?:def|class) (\w+)", f.read(), re.M):
                assert f"`{found}`" in documented, f"{found} in {name}"


def test_links_in_documentation():
    """files and headings exist"""
    folder = pathlib.Path(__file__).resolve().parent
    pages = [folder / "README.md", *(folder / "docs").glob("*.md")]

    def anchors(page):
        titles = re.findall(r"(?m)^#+ (.*)", page.read_text(encoding="utf-8"))
        return [re.sub(r"[^\w\- ]", "", x.lower()).replace(" ", "-") for x in titles]
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if not link.startswith("http"):
                name, _, anchor = link.partition("#")
                target = (page.parent / name).resolve() if name else page
                assert target.exists(), f"{link} in {page.name}"
                assert not anchor or anchor in anchors(target), f"{link} in {page.name}"


@pytest.mark.parametrize("name", ["D-LACBED", "cRED", "ECCI"])
def test_examples(name):
    """the input is complete and is for the right type of calculation"""
    folder = pathlib.Path(__file__).resolve().parent / "examples" / name
    here = felix.read_inputs(str(folder))
    rc = here[6]
    assert (bool(rc.cred_file), bool(rc.ecp)) == (name == "cRED", name == "ECCI")
    if name == "D-LACBED":
        rc.image_radius, rc.thickness = 8, rc.thickness[:1]
        sim.simulate(*here)
        assert here[5].lacbed_sim.shape == (1, 16, 16, 9)
        assert 0.1 < here[5].lacbed_sim.sum(axis=3).mean() < 1.01
    if name == "cRED":
        sim.prepare_crystal(*here[:3], here[4], rc)
        assert len(cred.load(here[0], here[4], rc).hkl) > 500


def test_blur(make):
    """the derivative for the blur is right, and it is refined with the rest"""
    here = make(initial_thickness=530.0, image_processing=1, blur_radius=0.9)
    cbed, rc = here[5:]
    sim.simulate(*here)
    images = sim.processed_simulation(cbed, rc, slice(None))
    d, changed = 1e-3, []
    for rc.blur_radius in (0.9 + d, 0.9 - d):
        changed.append(sim.processed_simulation(cbed, rc, slice(None)))
    rc.blur_radius = 0.9
    difference = (changed[0] - changed[1]) / (2 * d)
    assert np.allclose(sim.blur_derivative(rc, images), difference,
                       atol=1e-3 * np.abs(difference).max())
    # the right width, also for less than a pixel, and nothing is lost
    point = np.zeros((31, 31, 1))
    point[15, 15] = 1
    for radius in (0.2, 0.5, 2.0):
        spot = sim.blur(point, radius)[:, :, 0]
        assert np.isclose(spot.sum(), 1)
        assert np.isclose(spot.sum(axis=0) @ (np.arange(31) - 15)**2,
                          radius**2, rtol=1e-3)

    data = simulated_experiment(make, [0.6], noise=1e5, refine_mode='H',
                                image_processing=1, blur_radius=1.3)
    here = make(refine_mode='H', initial_thickness=525.0, image_processing=2,
                blur_radius=0.5)
    sim.simulate(*here)
    here[5].lacbed_expt_raw = data
    refine(here)
    rc = here[6]
    assert list(rc.refined_variable_type) == [40, 44]
    assert abs(rc.refined_variable[1] - 1.3) < 0.05
    assert abs(rc.refined_thickness - 530) < 2
