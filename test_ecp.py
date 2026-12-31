# -*- coding: utf-8 -*-
"""
Tests for electron channelling patterns:   python -m pytest test_ecp.py
"""
import os
import shutil

import numpy as np
import pytest
from skimage.io import imread

import felixrefine as felix
from pylix_modules import ecp
from test_felix import CIF, INP

SETTINGS = dict(ecp=1, accelerating_voltage_kv=20.0, image_radius=15, g_limit=0.8,
                ecp_angle=5.0, ecp_depth=[100.0, 500.0],
                incident_beam_direction=[0, 0, 1], normal=[0, 0, 1],
                x_direction=[1, 0, 0])


@pytest.fixture
def make(tmp_path):
    """returns a function that prepares a calculation, without felix.hkl"""
    def f(**changes):
        (tmp_path / "felix.cif").write_text(CIF)
        (tmp_path / "felix.inp").write_text(INP + "".join(
            f"{key} = {value!r}\n" for key, value in
            {**SETTINGS, **changes}.items()))
        return felix.read_inputs(str(tmp_path))
    return f


def slow_yield(here, k, step=2.0):
    """
    All beams included fully, and a sum over many thin slices of the crystal
    [n_depths]
    """
    xtal, basis, cell, _, bloch, _, rc = here
    table = ecp.Differences(xtal, basis, cell, bloch, rc)
    h = bloch.hkl_indices
    v, p = table(table.potential, h, h), table(table.atoms, h, h)
    s = ecp.deviations(bloch, k[None])[0]
    normal = k @ xtal.norm_dir_m
    m = 1 / np.sqrt(1 + bloch.g_pool @ xtal.norm_dir_m / normal)
    gamma, c = np.linalg.eig(m[:, None] * v * m + np.diag(s * m**2))
    slab = c @ np.diag(np.exp(1j * gamma * step)) @ np.linalg.inv(c)
    psi = np.zeros(len(h), complex)
    psi[0] = 1
    depths = np.array(rc.ecp_depth)
    z = np.arange(int(12 * depths.max() / step) + 1) * step
    result = np.empty(len(z))
    for i in range(len(z)):
        atoms = (m * psi).conj() @ p @ (m * psi)
        result[i] = atoms.real + 1 - np.linalg.norm(psi)**2
        psi = slab @ psi
    w = np.exp(-z / depths[:, None])
    w[:, 0] /= 2
    return w @ result * step / depths


@pytest.mark.parametrize("changes", [{}, dict(normal=[1, 0, 2]),
                                     dict(absorption_method=1)])
def test_yield(make, changes):
    """the same as a simple calculation with all beams"""
    here = make(**changes)
    images = ecp.simulate(here)
    k = ecp.directions(here[4], here[6])
    some = np.random.default_rng(1).choice(len(k), 12, replace=False)
    right = np.array([slow_yield(here, k[i]) for i in some]).T
    error = np.abs(images.reshape(2, -1)[:, some] - right).mean(axis=1)
    assert np.all(error < 0.06 * images.std(axis=(1, 2)))


def test_exact(make, monkeypatch):
    """no difference if there are no weak beams"""
    here = make(g_limit=0.6, normal=[1, 0, 3])
    monkeypatch.setattr(ecp, "STRONG", 0)
    k, table = ecp.prepare(here)
    result = []
    for i in (17, 401):
        found, n = ecp.one_block(here[0], here[4], table, k[[i]], [100., 500.])
        assert n == here[4].n_hkl
        result.append(found[:, 0])
    right = np.array([slow_yield(here, k[i], 0.5) for i in (17, 401)]).T
    assert np.allclose(np.transpose(result), right, atol=1e-3)


def test_many_weak_beams(make, monkeypatch):
    """
    weak beams that are together close to a Bragg condition.  With too few
    strong beams this happens often, and the yield was sometimes -2 or 25
    """
    here = make(ecp_depth=[100.0, 500.0])
    monkeypatch.setattr(ecp, "STRONG", 1.0)
    images = ecp.simulate(here)
    k = ecp.directions(here[4], here[6])
    some = np.random.default_rng(2).choice(len(k), 12, replace=False)
    right = np.array([slow_yield(here, k[i]) for i in some]).T
    error = np.abs(images.reshape(2, -1)[:, some] - right)
    assert np.all(error.mean(axis=1) < 0.25 * images.std(axis=(1, 2)))
    assert images.min() > 0 and images.max() < 4


def test_left_out_beams(make, monkeypatch):
    """the correction for the weakest beams: closer to a calculation with all"""
    def error():
        here = make(g_limit=1.2, normal=[1, 0, 3])
        k, table = ecp.prepare(here)
        some = np.random.default_rng(4).choice(len(k), 10, replace=False)
        found = np.array([ecp.one_block(here[0], here[4], table, k[[i]],
                                        [100., 500.])[0][:, 0] for i in some])
        return np.abs(found - right(here, k[some])).mean(axis=0)

    known = []

    def right(here, k):
        if not known:
            known.append(np.array([slow_yield(here, q) for q in k]))
        return known[0]
    with_them = error()
    monkeypatch.setattr(ecp.Block, "correct", lambda *args: None)
    assert np.all(with_them < 0.6 * error())


def test_accuracy_setting(make):
    """ecp_accuracy = 1 has more weak beams, and nearly the same result"""
    fast, slow = make(), make(ecp_accuracy=1)
    images = [ecp.simulate(here) for here in (fast, slow)]
    difference = np.abs(images[0] - images[1]).mean()
    assert 0 < difference < 0.05 * images[1].std()


def test_symmetry(make, monkeypatch):
    """equivalent pixels: the same pattern as from all pixels"""
    here = make(ecp_depth=[300.0])
    pixels, back = ecp.different_pixels(here[0], 30) \
        if hasattr(here[0], "norm_dir_m") else (None, None)
    few = ecp.simulate(here)[0]
    pixels, back = ecp.different_pixels(here[0], 30)
    assert len(pixels) < 900 / 6 and np.array_equal(pixels[back.ravel()][pixels], pixels)
    monkeypatch.setattr(ecp, "different_pixels", lambda xtal, n: (
        np.arange(n * n), np.arange(n * n)))
    every = ecp.simulate(here)[0]
    # the blocks do not have the symmetry, so small differences are possible
    assert np.abs(few - every).mean() < 0.05 * every.std()


def test_blocks():
    """blocks overlap, and the weights add up to 1 and have no steps"""
    n, size = 40, 12
    pixels = np.arange(n * n)
    total, largest = np.zeros(n * n), 0
    for which, weight in ecp.overlapping_blocks(pixels, n, size):
        total[which] += weight
        image = np.zeros(n * n)
        image[which] = weight
        image = image.reshape(n, n)
        largest = max(largest, np.abs(np.diff(image, axis=0)).max(),
                      np.abs(np.diff(image, axis=1)).max())
    assert np.allclose(total, 1) and largest < 0.2


def test_orientation(make):
    """bands are at the Bragg angle, x_direction is up and y to the right"""
    here = make(x_direction=[1, 0, 0])
    ecp.prepare(here)
    xtal, bloch, rc = here[0], here[4], here[6]
    k = ecp.directions(bloch, rc).reshape(30, 30, 3)
    assert np.all(np.diff(k[:, 5, 0]) < 0) and np.all(np.diff(k[5, :, 1]) > 0)
    tilt = np.degrees(np.arctan(k[..., 0] / k[..., 2]))
    assert np.isclose(tilt[0, 3], 5 * 29 / 30, atol=0.2)
    wavelength = 0.08588  # Angstroms, 20 kV
    angle = np.arcsin(wavelength / 2 / 3.95)
    j = np.flatnonzero(np.all(bloch.hkl_indices == [-1, 0, 0], axis=1))
    at = bloch.big_k_mag * np.array([[np.sin(angle), 0, np.cos(angle)]])
    assert np.isclose(ecp.deviations(bloch, at)[0, j] / bloch.big_k_mag, 0, atol=1e-5)


def test_run(make, tmp_path):
    """files, blur, and the mean yield"""
    here = make(ecp_blur=0.3, ecp_depth=300.0)
    images = ecp.run(here)
    assert images.shape == (1, 30, 30) and np.all(images > 0)
    file, = tmp_path.rglob("*_ecp_001_20kV_30nm.tif")
    assert np.allclose(imread(file), images[0]) and file.with_suffix(".png").exists()
    here[6].ecp_blur = 0
    assert ecp.simulate(here).std() > images.std()


def test_mean_free_path():
    """values of the TPP-2M formula, and the valence electrons in it"""
    for z, n in ((1, 1), (8, 6), (14, 4), (29, 11), (30, 12), (31, 3), (38, 2),
                 (44, 8), (64, 9), (72, 4), (79, 11), (82, 4), (92, 6)):
        assert ecp.valence_electrons(z) == n
    # Si, 8 atoms: 2.4 nm at 1 keV, and 28 nm at 20 keV
    free = [ecp.inelastic_mean_free_path(e, [(14, 8)], 5.431**3) for e in (1., 20.)]
    assert np.allclose(free, (23.9, 277), rtol=0.02)


def test_backscattering():
    """
    Monte Carlo simulation: directions, and the number of backscattered
    electrons against measured values (Si 0.17-0.18, Au 0.48-0.51 at 20 kV)
    """
    rng = np.random.default_rng(3)
    w = np.tile([0.6, 0, 0.8], (5000, 1))
    new = ecp.turn(w, np.full(5000, 0.3), rng)
    assert np.allclose(np.linalg.norm(new, axis=1), 1)
    assert np.allclose((new * w).sum(axis=1), 0.3)
    assert np.allclose(new.mean(axis=0), 0.3 * w[0], atol=0.05)
    down = np.tile([0, 0, 1.0], (4000, 1))
    for atoms, volume, low, high in (([(14, 8)], 160.2, 0.13, 0.23),
                                     ([(79, 4)], 67.85, 0.42, 0.56)):
        energy = ecp.escaped_energy(np.zeros(4000), down, 20.0, atoms, volume, rng)
        assert low < np.mean(energy > 0) < high and energy.max() <= 20


def test_mean_depth(make):
    """ecp_depth = 0: a little less than the inelastic mean free path"""
    here = make(ecp_depth=[0.0, 500.0])
    images = ecp.simulate(here)
    depth = here[6].ecp_depth
    assert depth[1] == 500 and len(images) == 2
    xtal, basis, cell = here[:3]
    atoms = [(basis.atomic_number[i], basis.occupancy[i])
             for i in cell.basis_atom_index]
    free = ecp.inelastic_mean_free_path(20.0, atoms, xtal.cell_volume)
    assert 0.8 * free < depth[0] < free
    assert np.isclose(ecp.mean_depth(here), depth[0], atol=0.5)
    # the same as this depth as a setting
    again = ecp.simulate(make(ecp_depth=[float(depth[0])]))
    assert np.allclose(again[0], images[0])


def test_example(tmp_path):
    """the example is complete, and has no thickness"""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "ECCI")
    for name in ("felix.cif", "felix.inp"):
        shutil.copy(os.path.join(here, name), tmp_path)
    here = felix.read_inputs(str(tmp_path))
    here[6].image_radius = 10
    images = ecp.run(here)
    assert images.shape == (2, 20, 20) and images.std() > 0.05


TRICLINIC = """data_x
_cell_length_a 4.1
_cell_length_b 5.3
_cell_length_c 6.2
_cell_angle_alpha 82
_cell_angle_beta 97
_cell_angle_gamma 105
_space_group_name_H-M_alt 'P 1'
_space_group_IT_number 1
loop_
_space_group_symop_operation_xyz
'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_symmetry_multiplicity
_atom_site_Wyckoff_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
_atom_site_occupancy
Nb1 Nb 1 a 0 0 0 0.4 1.
Ti1 Ti 1 a {0}0.31 {0}0.42 {0}0.27 0.4 1.
O1 O 1 a {0}0.63 {0}0.18 {0}0.71 0.5 1.
"""


def test_opposite_domain(make, monkeypatch):
    """
    The inverted structure gives the same as the beam, normal and x_direction
    reversed, with the pattern flipped left to right
    """
    def pattern(sign_of_atoms, sign):
        monkeypatch.setitem(globals(), "CIF", TRICLINIC.format(sign_of_atoms))
        return ecp.simulate(make(incident_beam_direction=[0, 0, sign],
                                 normal=[0, 0, sign], x_direction=[sign, 0, 0],
                                 ecp_depth=[100.0]))[0]
    domain, opposite, reverse = pattern("", 1), pattern("-", 1), pattern("", -1)
    assert np.allclose(reverse[:, ::-1], opposite, atol=1e-4)
    assert np.abs(domain - opposite).max() > 0.02


def test_wrong_settings(make):
    for wrong in (dict(ecp_depth=[-1.0]), dict(ecp_depth=[]), dict(ecp_angle=60.0)):
        with pytest.raises(ValueError, match="ecp_depth"):
            make(**wrong)
    with pytest.raises(ValueError, match="surface"):
        ecp.simulate(make(normal=[1, 0, 0]))
    with pytest.raises(ValueError, match="ecp_accuracy"):
        make(ecp_accuracy=2)
