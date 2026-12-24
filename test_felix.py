# -*- coding: utf-8 -*-
"""
Tests for Felix, about one minute:   python -m pytest test_felix.py

They use a made-up crystal and simulated 'experimental' data, so no input
files are needed.
"""
import numpy as np
import pytest
from scipy.linalg import eig, solve

import felixrefine as felix
from pylix_modules import pylix as px
from pylix_modules import pylix_class as pc
from pylix_modules import pylix_dicts as fu
from pylix_modules import simulate as sim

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
refine_method = 1
refinement_scale = -1.0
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


def test_absorption():
    """f' for Sr, compared with the integral of Bird & King at 200 kV"""
    s = np.array([0, .125, .25, .5])
    f = px.f_thomas(4 * np.pi * s, 0.5, 38, 2.0845e8)
    assert np.allclose(f, [0.2155, 0.2113, 0.2010, 0.1725], rtol=0.03)


def test_symop_convert():
    matrix, vector = px.symop_convert(["-y+1/2, x-y, z+0.25", "1/3+x, y, -Z"])
    assert np.allclose(matrix[0], [[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    assert np.allclose(vector, [[0.5, 0, 0.25], [1/3, 0, 0]])
    assert np.allclose(matrix[1], np.diag([1, 1, -1]))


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
    assert np.allclose(basis.occupancy[:3], [0.6, 0.4, 1])
    assert np.allclose(basis.atom_position[:2], [0, 0, 0.02])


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


@pytest.mark.parametrize("method", [0, 1])
def test_refinement(make, method):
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
                      refine_method=method)
    rc = everything[6]
    sim.simulate(*everything)
    everything[5].lacbed_expt_raw = data
    sim.refine(*everything)
    error = np.abs(rc.refined_variable - correct)
    # one at a time stops early when variables are correlated, like the two
    # coordinates here, so it can't be expected to be as accurate
    assert np.all(error < ([0.005, 0.005, 0.06, 0.04] if method == 0
                           else [0.0015, 0.0015, 0.03, 0.02]))
    assert abs(rc.thickness[rc.best_t] - 530) < (11 if method == 0 else 4)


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
