# -*- coding: utf-8 -*-
"""
Tests for continuous rotation data (cRED):   python -m pytest test_cred.py

The data are simulated, for a made-up crystal with a known structure, thickness
and orientation, and written in the format of PETS2.
"""
import os
import re
import shutil
import numpy as np
import pytest
from scipy.linalg import expm

import felixrefine as felix
from pylix_modules import joint
from pylix_modules import cred
from pylix_modules import frames as fr
from pylix_modules import potential as pot
from pylix_modules import pylix as px
from pylix_modules import report
from pylix_modules import simulate as sim
from pylix_modules import strategy as st
from test_felix import CIF, INP

STEP, N_FRAMES = 0.2, 300
SETTINGS = dict(cred_file='data.cif_pets', cred_profiles='curves.dat',
                g_limit=1.6, min_strong_beams=30, initial_thickness=400.0,
                refine_mode='S', precision=0.00005, scale_points=1,
                cred_error=0.02)


def turned(axis, degrees):
    """rotation matrix about x, y or z"""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


MOUNT = turned(2, 23) @ turned(1, 37) @ turned(0, 11)  # of the crystal
B = np.diag([1 / 3.95, 1 / 3.95, 1 / 4.05])


def write_pets(path, reflections=(), beta=0.0, merged=5, beta_0=0.0):
    """a .cif_pets file, virtual frames move by one frame"""
    ub = MOUNT @ B
    names = [f"_diffrn_zone_axis_{x}" for x in (
        "id", "u", "v", "w", "precession_angle", "alpha", "beta", "omega",
        "scale")]
    lines = ["data_pets"]
    lines += [f"_cell_length_{x} {v}" for x, v in zip("abc", (3.95, 3.95, 4.05))]
    lines += [f"_cell_angle_{x} 90.0" for x in ("alpha", "beta", "gamma")]
    lines += ["_diffrn_radiation_wavelength 0.02508(2)"]
    lines += [f"_diffrn_orient_matrix_UB_{i+1}{j+1} {ub[i, j]:.7f}"
              for i in range(3) for j in range(3)]
    lines += [f"Virtual frame settings: number of merged frames: {merged}",
              "step between frames: 1", "", "loop_"] + names
    n = N_FRAMES - merged + 1
    lines += [f"{i+1} 0 0 1 0 {-30+(i+(merged-1)/2)*STEP:.4f} {beta_0+beta*i:.3f} 0 1"
              for i in range(n)]
    lines += ["", "loop_"] + [f"_refln_{x}" for x in (
        "index_h", "index_k", "index_l", "intensity_meas", "intensity_sigma",
        "zone_axis_id")]
    lines += [f"{h} {k} {l_} {i:.4f} {s:.4f} {z}" for h, k, l_, i, s, z in
              (reflections if len(reflections) else [(1, 0, 0, 1, 1, 1)])]
    path.write_text("\n".join(lines) + "\n")


def write_profiles(path, curves):
    """rocking curves with the fixed columns of PETS2"""
    text = ""
    for n, (hkl, frame, counts, error) in enumerate(curves):
        text += f"#  {n+1}\n"
        for f, i, s in zip(frame, counts, error):
            text += "".join(f"{x:4d}" for x in hkl) + f"{0:14.5f}" * 3 \
                + f"{i:16.4f}{s:14.4f}{0:12.4f}{f+1:4d}{0:9.3f}\n"
        text += "\n"
    path.write_text(text)


def make_in(tmp_path):
    """returns a function that prepares a calculation in this folder"""
    def f(cif=CIF, **changes):
        (tmp_path / "felix.cif").write_text(cif)
        if not (tmp_path / "data.cif_pets").exists():
            write_pets(tmp_path / "data.cif_pets")
        (tmp_path / "felix.inp").write_text(INP + "".join(
            f"{key} = {value!r}\n" for key, value in
            {**SETTINGS, **changes}.items()))
        return felix.read_inputs(str(tmp_path))
    return f


@pytest.fixture
def make(tmp_path):
    """returns a function that prepares a calculation"""
    return make_in(tmp_path)


def prepared(here):
    """wave vector and coordinates"""
    sim.prepare_crystal(*here[:3], here[4], here[6])
    return here


def empty_data(here, turn=None):
    """the frames, without reflections"""
    pets = cred.read_pets(os.path.join(here[6].path, "data.cif_pets"))
    angle = np.radians(-30 + STEP * np.arange(N_FRAMES))
    return cred.Rotation(
        cred.crystal_orientation(here[0], pets), angle, np.radians(STEP),
        np.zeros((N_FRAMES, 2)) if turn is None else turn,
        *[None] * 6)


def crossings(here, data, limit=1.1, speed=0.25, half=4):
    """all reflections that cross the Ewald sphere, with a few frames each"""
    xtal, bloch = here[0], here[4]
    n = np.arange(-5, 6)
    hkl = np.stack(np.meshgrid(n, n, n, indexing='ij'), -1).reshape(-1, 3)
    size = np.linalg.norm(hkl @ B, axis=1)
    hkl = hkl[(size > 0.2) & (size < limit)]
    frames = np.arange(N_FRAMES)
    found = []
    for h in hkl:
        s, g = cred.deviation(xtal, bloch, data, np.tile(h, (N_FRAMES, 1)), frames)
        for k in np.flatnonzero(s[1:] * s[:-1] < 0):
            f = k + s[k] / (s[k] - s[k+1])
            quick = abs(g[k, 1]) / np.linalg.norm(g[k, :2])
            wide = int(np.ceil(half / quick))
            if quick > speed and wide < f < N_FRAMES - 1 - wide:
                rows = np.arange(round(f) - wide, round(f) + wide + 1)
                found.append((h, np.column_stack((rows, 0*rows + 1., 0*rows + 1.)),
                              f))
    cred.set_rows(data, [x[:2] for x in found])
    data.centre = np.array([x[2] for x in found])
    return data


def wobble():
    """a stage that does not turn with a constant speed about a fixed axis"""
    x = np.arange(N_FRAMES) / N_FRAMES
    return np.radians(np.column_stack((0.25 * np.sin(5 * x) - 0.1,
                                       0.1 * x**2 + 0.05)))


def beam_directions(width, n=60):
    """equal parts of a Lorentzian, many more than the refinement uses"""
    angle = np.pi * ((np.arange(n) + 0.5) / n - 0.5)
    return np.radians(width) * np.tan(angle) if width else np.zeros(1)


def simulated_data(make, tmp_path, turn=None, noise=0.0, thickness=400.0,
                   change=None, blur=0.01, beam=0.0, sampling=1.0,
                   **settings):
    """writes simulated data for the structure in CIF, after change(here)"""
    here = prepared(make(**settings))
    if change:
        change(here)
    data = crossings(here, empty_data(here, turn))
    rows = 1e6 * cred.simulate(
        here, data, thickness, sampling, beam_directions(beam)
        )[:, 0].astype(float).mean(axis=0)
    # curves of real crystals are broad
    g = cred.deviation(here[0], here[4], data, data.hkl, data.centre)[1]
    rows = cred.blurred(data, g, rows, 0, blur)
    rng = np.random.default_rng(3)
    error = noise * np.sqrt(rows * 1e3) + 1.0
    counts = rows + error * rng.normal(size=len(rows)) * (noise > 0)
    write_profiles(tmp_path / "curves.dat", [
        (data.hkl[i], data.frame[k], counts[k], error[k])
        for i in range(len(data.hkl))
        for k in [slice(data.first[i], data.first[i+1])]])
    return data


# ---------------------------------------------------------------------------
# input and geometry
# ---------------------------------------------------------------------------
def test_read_pets(tmp_path):
    path = tmp_path / "x.cif_pets"
    write_pets(path, [(-20, 0, 3, 5.5, 0.5, 2)], merged=3)
    pets = cred.read_pets(path)
    assert pets['wavelength'] == 0.02508 and pets['merged'] == 3
    assert np.allclose(pets['ub'], MOUNT @ B, atol=1e-6)
    assert len(pets['angle']) == N_FRAMES - 2
    assert pets['data'].tolist() == [[-20, 0, 3, 5.5, 0.5, 2]]
    text = path.read_text()
    path.write_text(text.replace("_diffrn_orient_matrix_UB_22", "_other"))
    with pytest.raises(ValueError, match="UB_22"):
        cred.read_pets(path)
    write_pets(path, beta=0.1)
    with pytest.raises(ValueError, match="beta"):
        cred.read_pets(path)


def test_second_tilt(make, tmp_path):
    """a large beta that changes a little, as PETS writes it for some holders"""
    write_pets(tmp_path / "data.cif_pets", beta=0.01, merged=1, beta_0=12.0)
    write_profiles(tmp_path / "curves.dat", [
        ((1, 0, 0), np.arange(5), np.ones(5), np.ones(5))])
    here = prepared(make())
    data = cred.load_pets(here[0], here[4], here[6])
    for f in (0, 120, N_FRAMES - 1):
        right = turned(0, -30 + STEP * f) @ turned(1, 12 + 0.01 * f) @ MOUNT
        # only the direction of the beam matters
        assert np.allclose(cred.rotations(data, [f])[0][2], right[2], atol=3e-4)


def test_steady_angles(capsys):
    """errors of single frames are removed, a changing speed is not"""
    n = np.arange(200)
    good = dict(angle=-30 + 0.1 * n + 0.3 * np.sin(n / 30), beta=0.001 * n)
    for a, b in zip(cred.steady_angles(good), (good['angle'], good['beta'])):
        assert np.array_equal(a, b)
    rng = np.random.default_rng(0)
    line = -30 + 0.1 * n
    a, b = cred.steady_angles(dict(angle=line + rng.normal(0, 0.03, 200),
                                   beta=rng.normal(0.1, 0.03, 200)))
    assert np.allclose(a, line, atol=0.01) and np.allclose(b, 0.1, atol=0.01)
    assert "errors of 0.03" in capsys.readouterr().out
    # numbers with three decimals are not noise
    a = np.round(line, 3)
    assert cred.steady_angles(dict(angle=a, beta=0 * a))[0] is a


def test_thickness_at_the_end_of_the_range(make, tmp_path, capsys):
    simulated_data(make, tmp_path, thickness=430.0)
    for last, wrong in ((301.0, True), (501.0, False)):
        here = prepared(make(refine_mode='D', atomic_sites=[2],
                             initial_thickness=200.0, final_thickness=last,
                             delta_thickness=50.0))
        data = cred.load(here[0], here[4], here[6])
        cred.start_refinement(here, data)
        assert ("end of the range" in capsys.readouterr().out) == wrong
        assert any("end of the range" in x for x in here[6].warnings) == wrong


def test_read_profiles(tmp_path):
    """also when the indices touch, and frames in decreasing order"""
    path = tmp_path / "x.dat"
    write_profiles(path, [((-101, 2, -110), [9, 8], [5.0, 7.0], [1.0, 2.0]),
                          ((1, 1, 0), [0], [3.0], [1.0])])
    curves = cred.read_profiles(path)
    assert curves[0][0].tolist() == [-101, 2, -110]
    assert curves[0][1].tolist() == [[9, 5, 1], [8, 7, 2]]
    assert len(curves) == 2 and curves[1][1].tolist() == [[0, 3, 1]]


def test_bragg_position():
    f = np.arange(30.0)
    curve = np.exp(-(f - 12.3)**2 / 4)
    curve[25] = 0.2  # something else
    assert np.isclose(cred.bragg_position(f, curve), 12.3, atol=0.1)
    assert np.isclose(cred.bragg_position(f[::-1], curve[::-1]), 12.3, atol=0.1)
    # narrow curves, integrated over each frame
    fine = np.arange(-0.5, 29.5, 0.01) + 0.005
    for centre in np.arange(11, 12, 0.1):
        curve = np.exp(-(fine - centre)**2 / (2 * 0.6**2)).reshape(30, -1).sum(1)
        assert np.isclose(cred.bragg_position(f, curve), centre, atol=0.06)


def test_wrong_unit_cell(make, tmp_path):
    with pytest.raises(ValueError, match="unit cell"):
        empty_data(prepared(make(cif=CIF.replace("_cell_length_c 4.05",
                                                 "_cell_length_c 4.5"))))


def test_wrong_voltage(make, tmp_path):
    simulated_data(make, tmp_path)
    here = prepared(make(accelerating_voltage_kv=120.0))
    with pytest.raises(ValueError, match="wavelength"):
        cred.load(here[0], here[4], here[6])


def test_rotation_geometry(make):
    """compared with vectors turned one after the other, and |K + g| - |K|"""
    here = prepared(make())
    xtal, bloch = here[0], here[4]
    data = empty_data(here, wobble())
    m = cred.rotations(data, [0, 10.5, N_FRAMES - 1, N_FRAMES - 0.5])
    assert np.allclose(m @ m.transpose(0, 2, 1), np.eye(3))
    assert np.allclose(np.linalg.det(m), 1)
    data.turn = np.zeros((N_FRAMES, 2))
    hkl, frame = np.array([[1, 2, -1], [0, 0, 3], [-2, 1, 1]]), [0, 55.25, 200]
    s, g = cred.deviation(xtal, bloch, data, hkl, frame)
    k = np.array([0, 0, -bloch.big_k_mag])
    for i in range(3):
        right = 2 * np.pi * turned(0, -30 + STEP * frame[i]) @ MOUNT @ B @ hkl[i]
        assert np.allclose(g[i], right, atol=1e-5)
        exact = bloch.big_k_mag - np.linalg.norm(k + right)
        assert np.isclose(s[i], exact, rtol=0.02)
    # corrections are rotations about x and y
    data.turn[:] = np.radians([0.0, 0.3])
    assert np.allclose(cred.rotations(data, [0])[0],
                       turned(1, 0.3) @ turned(0, -30) @ MOUNT, atol=1e-6)


def test_index_codes():
    hkl = np.random.default_rng(0).integers(-300, 300, (500, 3))
    table, place = cred.index_table([hkl[:200], hkl[200:]])
    assert np.array_equal(table[place(hkl)], hkl)
    code = cred.index_code(table)  # different, and in the same order
    assert np.all(np.diff(code) > 0)


@pytest.mark.parametrize("window", [0, 15])
def test_find_orientation(make, capsys, window):
    """a rolling window finds the wobble of the stage, one correction can't"""
    here = prepared(make())
    xtal, bloch = here[0], here[4]
    data = crossings(here, empty_data(here, wobble()))
    rng = np.random.default_rng(1)
    data.centre = data.centre + rng.normal(size=len(data.centre)) * 0.1
    data.centre[::40] += 5  # a few are wrong
    data.turn = np.zeros((N_FRAMES, 2))
    before = np.median(np.abs(cred.bragg_error(xtal, bloch, data)[0]))
    cred.find_orientation(xtal, bloch, data, window)
    after = np.median(np.abs(cred.bragg_error(xtal, bloch, data)[0]))
    k = slice(20, -20)
    error = np.degrees(np.abs(data.turn - wobble())[k])
    if window:
        assert np.median(error) < 0.015 and error.max() < 0.08
        assert after < 0.2 * before
        assert "left out" in capsys.readouterr().out
    else:
        assert after > 0.03


def test_bragg_error_in_frames(make):
    """predicted - observed frame"""
    here = prepared(make())
    data = crossings(here, empty_data(here))
    data.centre = data.centre - 0.5
    assert np.allclose(cred.bragg_error(here[0], here[4], data)[1], 0.5, atol=0.02)


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
def test_stacked_propagation():
    """the same as sim.propagate and the matrix exponential"""
    rng = np.random.default_rng(0)
    n = 12
    v = rng.normal(size=(3, n, n)) + 1j * rng.normal(size=(3, n, n))
    v = 2e-3 * (v + v.conj().transpose(0, 2, 1)) + 2e-4j * (
        v + v.conj().transpose(0, 2, 1))
    s = rng.normal(size=(3, 5, n)) * 0.05
    s[:, :, 0] = 0
    m = 1 + 0.02 * rng.random((3, n))
    m[:, 0] = 1
    scale, t = np.array([1.0, 1.1, 1.3]), np.array([150.0, 740.0])
    out = np.array([[1, 3], [2, 5], [4, 4]])
    result = cred.propagate(v, s, m, scale, t, out)
    for b in range(3):
        other = sim.propagate(v[b], s[b], np.tile(m[b], (5, 1)), t * scale[b],
                              out[b], 1)
        assert np.allclose(result[:, b], other, atol=2e-6)
        a = m[b][:, None] * v[b] * m[b] + np.diag(s[b, 2] * m[b]**2)
        wave = expm(1j * a * t[1] * scale[b])[:, 0] * m[b] / m[b, 0]
        assert np.allclose(result[1, b, 2], np.abs(wave[out[b]])**2, atol=2e-6)


def test_same_potential_as_lacbed(make):
    """structure factors are those of px.Fg_matrix, for any absorption"""
    for method in (0, 1, 2):
        here = prepared(make(absorption_method=method))
        xtal, basis, cell, _, bloch, _, rc = here
        data = crossings(here, empty_data(here))
        cred.choose_beams(here, data, 30)
        block = data.blocks[10]
        table = cred.structure_table(here, data.table)
        bloch.hkl_indices, bloch.n_hkl = block.strong, len(block.strong)
        bloch.g_pool = block.strong @ np.array(
            [xtal.ar_vec_m, xtal.br_vec_m, xtal.cr_vec_m])
        px.Fg_matrix(xtal, basis, cell, bloch, rc)
        assert np.allclose(table[block.inside], 2 * np.pi**2 * bloch.ug_matrix
                           / bloch.big_k_mag, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("plate", [0, 1])
def test_frames_are_integrals(make, plate):
    """
    compared with a matrix exponential for many angles in one frame, with all
    beams in the calculation
    """
    direction = MOUNT[2] @ np.diag([1, 1, 0.9]) + [0.2, 0, 0]
    here = prepared(make(plate=plate, normal=direction.tolist(),
                         min_strong_beams=500,
                         g_limit=1.0))
    xtal, _, _, _, bloch, _, rc = here
    data = crossings(here, empty_data(here, wobble()), limit=0.9)
    result = cred.simulate(here, data, [430.0], 8.0)[0]
    block = max(data.blocks, key=lambda b: len(b.rows))
    frame = block.frames[1]
    u = cred.structure_table(here, data.table)[block.inside]
    np.fill_diagonal(u, 1j * np.diag(u).imag)
    total = 0
    normal = xtal.t_mat_c2o @ rc.normal
    normal /= np.linalg.norm(normal)
    angles = frame + (np.arange(40) + 0.5) / 40 - 0.5
    for r in cred.rotations(data, angles):
        g = block.strong @ xtal.t_mat_cr2or.T @ r.T
        s = g[:, 2] - np.sum(g**2, axis=1) / (2 * bloch.big_k_mag)
        t, m = 430.0, np.ones(len(g))
        if plate:
            n = r @ normal
            t = t / abs(n[2])
            m = 1 / np.sqrt(1 + g @ n / (-bloch.big_k_mag * n[2]))
        a = m[:, None] * u * m + np.diag(s * m**2)
        total = total + np.abs(expm(1j * a * t)[:, 0] * m)**2 / 40
    rows = data.frame[block.rows] == frame
    assert rows.sum() > 3
    assert np.allclose(result[block.rows[rows]], total[block.beam[rows]],
                       atol=(6e-3 if plate else 2e-3) * total[1:].max())


def test_plate_edge_on(make):
    here = prepared(make(plate=1, normal=MOUNT[0].tolist()))
    data = crossings(here, empty_data(here))
    with pytest.raises(ValueError, match="edge-on"):
        cred.simulate(here, data, 400.0)


def test_thin_crystal_is_kinematic(make):
    """integrated intensity proportional to |U|^2 / speed for a thin crystal"""
    here = prepared(make(absorption_method=0))
    data = crossings(here, empty_data(here), half=30, speed=0.5, limit=0.9)
    result = data.total(cred.simulate(here, data, 25.0)[0])
    g = cred.deviation(here[0], here[4], data, data.hkl, data.centre)[1]
    ratio = result * np.abs(g[:, 1]) / np.abs(
        cred.structure_table(here, data.hkl))**2
    strong = result > np.median(result)
    assert np.std(ratio[strong]) < 0.1 * np.mean(ratio[strong])


def test_sampling_and_beams(make, capsys):
    """finer sampling changes nothing, and too few beams give a warning"""
    here = prepared(make(initial_thickness=600.0))
    rc = here[6]
    data = crossings(here, empty_data(here))
    one = data.total(cred.simulate(here, data, 600.0)[0])
    two = data.total(cred.simulate(here, data, 600.0, 3.0)[0])
    assert np.abs(one - two).sum() < 0.005 * two.sum()
    good = cred.check_beams(here, data)
    assert np.array_equal(one, data.total(cred.simulate(here, data, 600.0)[0]))
    rc.min_strong_beams, rc.g_limit = 5, 2 * np.pi * 0.5
    data.blocks = None
    cred.simulate(here, data, 600.0)
    assert cred.check_beams(here, data) > 2 * good
    assert "too few beams" in rc.warnings[-1]


def test_beams_where_they_are_needed(make):
    """more beams in some frames than others, for the same time"""
    here = prepared(make())
    data = crossings(here, empty_data(here, wobble()))
    cred.choose_beams(here, data, 30)
    n = np.array([len(b.strong) for b in data.blocks])
    assert n.max() > n.min() and 25 < np.sqrt(np.mean(n**2)) <= 30
    for b in data.blocks:  # measured ones are always there
        assert np.array_equal(b.strong[b.beam], data.hkl[data.reflection[b.rows]])


@pytest.mark.parametrize("options", [
    dict(refine_mode='BD'), dict(refine_mode='BD', plate=1, normal=[0, 0, 1]),
    dict(refine_mode='JK', scatter_factor_method=4),
    dict(refine_mode='JK', scatter_factor_method=4, atomic_sites=[],
         same_kappa=1, charge_groups=[[2], {0: 1, 3: -0.5}, [1, 4]]),
    dict(refine_mode='AB', ug_list=[[1, 0, 0], [1, 0, 1]])])
def test_direct_derivatives(make, options):
    """derivatives from the eigenvectors are the same as finite differences"""
    here = prepared(make(**options))
    basis, rc = here[1], here[6]
    if rc.refined_variable is None or len(rc.refined_variable) == 0:
        cred.st.set_up_variables(here[0], basis, rc)
    data = crossings(here, empty_data(here), limit=0.8)
    data.tilts = cred.beam_tilts(0.05)
    cred.choose_beams(here, data, 10**4)  # no weak beams
    values = np.array(rc.refined_variable, dtype=float)
    direct = cred.direct_slopes(here, data, values, 400.0, 0.1, 0.05, None)
    for i in range(len(values)):
        d = 0.05 * rc.refined_variable_scale[i] * np.eye(len(values))[i]
        more, less = (cred.simulate_at(here, data, values + x, 400.0, 0.1, 0.05)[0]
                      for x in (d, -d))
        slope = (more - less) / (2 * d[i])
        assert np.linalg.norm(slope) > 0
        assert np.linalg.norm(direct[i] - slope) < 0.01 * np.linalg.norm(slope)


# ---------------------------------------------------------------------------
# refinement
# ---------------------------------------------------------------------------
def test_symmetry_groups(make):
    here = make()
    hkl = np.array([[1, 2, 3], [2, -1, 3], [1, 2, -3], [-1, 2, 3], [1, 2, 2]])
    group = cred.equivalents(here[0], hkl)
    assert len(set(group[:4])) == 1 and group[4] != group[0]


def test_equations_of_the_misfit(make):
    """derivatives of the figure of merit, with a scale that changes"""
    here = prepared(make(scale_points=3))
    rc = here[6]
    data = crossings(here, empty_data(here))
    rng = np.random.default_rng(0)
    i_0 = data.total(cred.simulate(here, data, 400.0)[0])
    data.counts = data.counts * np.repeat(
        i_0 * rng.normal(1, 0.1, len(i_0)) * (1 + data.centre / 300),
        np.diff(data.first))
    data.error = data.error * i_0.mean() * 0.01
    compare = cred.Comparison(data, rc)
    d = i_0 * rng.normal(size=(2, len(i_0)))
    _, vector = compare.equations(i_0, d)
    for k in range(2):
        change = [compare.misfit(i_0 + x * d[k]).mean() for x in (1e-4, -1e-4)]
        assert np.isclose(-(change[0] - change[1]) / 2e-4,
                          2 * vector[:, k].sum(), rtol=1e-3)


def frame_data(here):
    """complete curves for tests of single frames"""
    data = crossings(here, empty_data(here), half=6)
    data.by_frame, data.path = True, cred.path_ratio(here, data)
    data.axis = cred.tilt_axes(here, data)
    return data


def test_blur_of_the_curves(make):
    here = prepared(make())
    data = frame_data(here)
    peak = np.zeros(len(data.frame))
    middle = (data.first[:-1] + data.first[1:]) // 2
    peak[middle] = 1.0
    away = data.frame - data.frame[middle][data.reflection]
    # nothing changes without blur, and a Lorentzian with linear interpolation
    assert np.allclose(cred.blurred_rows(data, peak, (1e-9, 0.1, 0.0)), peak,
                       atol=0.1)
    width = np.radians(0.1) / data.step * np.hypot(1, data.path)
    x = np.tan(np.pi * ((np.arange(20000) + 0.5) / 20000 - 0.5))
    curve = cred.blurred_rows(data, peak, (0.1, 0.1, 0.0))
    for i in (0, 9):
        k = slice(data.first[i], data.first[i+1])
        right = [np.maximum(1 - np.abs(width[i] * x - a), 0).mean()
                 for a in away[k]]
        assert np.allclose(curve[k], right, atol=1e-3)
    for bend in (0.2, -0.2):
        curve = cred.blurred_rows(data, peak, (0.0005, bend, 0.4))
        assert np.allclose(data.total(curve), 1, atol=0.03)
        assert np.abs(data.total(curve * away)).max() < 0.15  # no shift
        third = data.total(curve * away**3)
        assert np.all(third * bend > 0)  # tail for both directions
    # a smooth function of the bending
    x = [cred.blurred_rows(data, peak, (0.01, b, 0.4)) for b in (-1e-3, 0, 1e-3)]
    assert np.abs(x[0] - x[1]).max() < 0.02 and np.abs(x[2] - x[1]).max() < 0.02


def test_mosaic_matrix():
    """half widths about the principal axes, their uncertainties and limits"""
    turn = turned(0, 25) @ turned(2, 40)
    m = turn @ np.diag([0.05, 0.002, 0.01]) @ turn.T
    six = np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])
    assert np.allclose(cred.mosaic_matrix(six), m)
    width, axes, error = cred.principal_widths(six, 1e-6 * np.eye(6))
    assert np.allclose(width, [0.05, 0.01, 0.002])
    assert np.allclose(np.abs(np.sum(axes * turn.T[[0, 2, 1]], axis=1)), 1)
    change = [(cred.principal_widths(six + 1e-6 * d)[0] - width) / 1e-6
              for d in np.eye(6)]
    assert np.allclose(error, 1e-3 * np.linalg.norm(change, axis=0), rtol=1e-3)
    # no width below 0 or much larger than before
    blur = np.array([*six, 0.1, 0.9])
    new = cred.limited_blur(blur, [0, 0, 0, 0, 0, 0, 0.3, 0.3])
    assert np.allclose(new, [*six, 0.2, 1.0])
    new = cred.limited_blur(blur, [-0.1, 1, 0, 0, 0, 0, 0, 0])
    width = cred.principal_widths(new[:6])[0]
    assert width.min() > -1e-9 and width.max() < 0.156


def test_anisotropic_blur(make):
    """each curve has the width of the tilt that moves its reflection"""
    here = prepared(make())
    data = frame_data(here)
    peak = np.zeros(len(data.frame))
    peak[(data.first[:-1] + data.first[1:]) // 2] = 1.0
    same = cred.blurred_rows(data, peak, (0.05, 0.1, 0.3))
    assert np.allclose(same, cred.blurred_rows(
        data, peak, (0.05, 0.05, 0.05, 0, 0, 0, 0.1, 0.3)))
    six = np.array([0.08, 0.02, 0.04, 0.01, -0.02, 0.005])
    curves = cred.blurred_rows(data, peak, (*six, 0.1, 0.3))
    for i in (0, 7, 20):
        # a small tilt about any axis: only the part along data.axis changes s
        r = cred.rotations(data, data.centre[i:i+1])[0]
        g = r @ here[0].t_mat_cr2or @ data.hkl[i]
        moved = [np.cross(r @ d, g)[2] for d in np.eye(3)]
        width = np.linalg.norm(cred.mosaic_matrix(six) @ moved) \
            / np.linalg.norm(g[:2])
        k = slice(data.first[i], data.first[i+1])
        assert np.allclose(curves[k], cred.blurred_rows(
            data, peak, (width, 0.1, 0.3))[k])


def test_errors_of_single_frames(make):
    """the same as with the complete covariance matrix"""
    here = prepared(make(scale_points=2, fit_frames=1))
    rc = here[6]
    data = frame_data(here)
    rng = np.random.default_rng(0)
    rows = cred.blurred_rows(data, cred.simulate(here, data, 400.0, 2.0)[0].astype(
        float), (0.05, 0.1, 0.3))
    data.counts = 1e6 * rows * rng.normal(1, 0.05, len(rows))
    data.error = np.full(len(rows), 1e6 * rows.max() * 1e-3)
    compare = cred.comparison(data, rc)
    whiten = compare.whitening(rows)
    x = rng.normal(size=(2, len(rows)))
    white = whiten(x)
    slope = cred.slopes(data, rows)
    for i in (0, 7):
        k = slice(data.first[i], data.first[i+1])
        assert np.allclose(slope[k], np.gradient(rows[k]))
        size = data.counts[k].sum() / rows[k].sum()
        u = size * rc.cred_error * rows[k]
        v = size * rc.position_error / STEP * slope[k]
        matrix = np.diag(data.error[k]**2 + (
            rc.frame_error * data.counts[k].max())**2) \
            + np.outer(u, u) + np.outer(v, v)
        assert np.allclose(white[:, k] @ white[:, k].T,
                           x[:, k] @ np.linalg.inv(matrix) @ x[:, k].T)
    # the scale is right, even if the shape is wrong
    assert np.allclose(compare.scale(rows), 1e6, rtol=0.02)
    wrong = cred.blurred_rows(data, rows, (0.1, 0.0, 0.0))
    ratio = data.total(wrong).sum() / data.total(rows).sum()
    assert np.allclose(compare.scale(wrong), 1e6 / ratio, rtol=0.3)
    # one value for each reflection, and the derivative of the figure of merit
    assert len(compare.misfit(rows)) == len(data.hkl)
    d = rows * np.repeat(rng.normal(size=len(data.hkl)), np.diff(data.first))
    _, vector = compare.equations(rows, d[None])
    more, less = (compare.misfit(rows + 1e-4 * s * d).mean() for s in (1, -1))
    assert np.isclose(-(more - less) / 2e-4, 2 * vector.sum(), rtol=0.05)


def test_derivatives_of_single_frames(make):
    here = make(refine_mode='D', thickness_spread=0.15, fit_frames=1)
    prepared(here)
    data = frame_data(here)
    b = here[6].refined_variable
    p = np.array([400.0, 0.15, 0.03, 0.1, 0.3])

    def at(p):
        return cred.simulate_at(here, data, b, p[0], p[1], 0.0, p[2:])
    now, easy = at(p)
    assert len(now) == len(data.frame) and len(easy) == 5
    for k, d in enumerate((2.0, 0.005, 5e-4, 5e-4, 5e-3)):
        step = d * (np.arange(5) == k)
        difference = (at(p + step)[0] - at(p - step)[0]) / (2 * d)
        assert np.allclose(easy[k], difference,
                           atol=0.03 * np.abs(difference).max())


def test_derivatives_of_anisotropic_mosaic(make):
    here = prepared(make(refine_mode='D', fit_frames=1))
    data = frame_data(here)
    b = here[6].refined_variable
    p = np.array([0.05, 0.02, 0.03, 0.01, 0.005, -0.01, 0.1, 0.3])
    easy = cred.simulate_at(here, data, b, 400.0, 0.0, 0.0, p)[1]
    assert len(easy) == 9
    for k in range(8):
        d = 5e-4 * (np.arange(8) == k)
        more, less = (cred.simulate_at(here, data, b, 400.0, 0.0, 0.0, x)[0]
                      for x in (p + d, p - d))
        difference = (more - less) / 1e-3
        assert np.allclose(easy[k+1], difference,
                           atol=0.05 * np.abs(difference).max())


def test_anisotropic_mosaic_is_found(make, tmp_path, capsys):
    """known answer, together with a coordinate, the bending and the thickness"""
    true = simulated_data(make, tmp_path, wobble(), noise=0.1, thickness=430.0,
                          blur=0.0, sampling=4.0)
    here = prepared(make())
    true.counts = np.concatenate([c[:, 1] for _, c in cred.read_profiles(
        tmp_path / "curves.dat")])
    true.path, true.axis = cred.path_ratio(here, true), cred.tilt_axes(here, true)
    six = np.array([0.08, 0.02, 0.03, 0.02, 0.0, 0.01])
    size = np.maximum.reduceat(true.counts, true.first[:-1])
    rows = cred.blurred_rows(true, true.counts, (*six, 0.2, 0.3)) + 0.01 \
        * size[true.reflection] * np.random.default_rng(1).normal(
            size=len(true.counts))
    write_profiles(tmp_path / "curves.dat", [
        (true.hkl[i], true.frame[k], rows[k], true.error[k])
        for i in range(len(true.hkl))
        for k in [slice(true.first[i], true.first[i+1])]])
    settings = dict(
        cif=CIF.replace("0.5 0.5 0.52 1 0.4", "0.5 0.5 0.51 1 0.4"),
        refine_mode='B', atomic_sites=[2], initial_thickness=400.0,
        orientation_window=15, frame_error=0.01, anisotropic_mosaic=1)
    with pytest.raises(ValueError, match="fit_frames"):
        cred.run(make(**settings))
    here = make(**settings, fit_frames=1)
    data = cred.run(here)
    width, axes, error = cred.principal_widths(data.blur[:6],
                                               data.blur_sigma[:6, :6])
    right, right_axes, _ = cred.principal_widths(six)
    assert np.allclose(width, right, atol=0.012) and np.all(error < 0.02)
    assert abs(axes[0] @ right_axes[0]) > 0.98
    assert abs(here[6].refined_thickness - 430) < 10
    assert abs(here[6].best_var[0] - 0.52) < 0.002
    assert "half widths of tilts" in capsys.readouterr().out


def test_refinement_of_single_frames(make, tmp_path, capsys):
    """
    Known answer, with a bent crystal, a wobble of the stage and noise.  The
    width and the tail of the curves are found too.
    """
    true = simulated_data(make, tmp_path, wobble(), noise=0.1, thickness=430.0,
                          blur=0.0, sampling=4.0)
    here = prepared(make())
    true.counts = np.concatenate([c[:, 1] for _, c in cred.read_profiles(
        tmp_path / "curves.dat")])
    true.path = cred.path_ratio(here, true)
    size = np.maximum.reduceat(true.counts, true.first[:-1])
    rng = np.random.default_rng(1)
    rows = cred.blurred_rows(true, true.counts, (0.03, 0.25, 0.4)) \
        + 0.01 * size[true.reflection] * rng.normal(size=len(true.counts))
    write_profiles(tmp_path / "curves.dat", [
        (true.hkl[i], true.frame[k], rows[k], true.error[k])
        for i in range(len(true.hkl))
        for k in [slice(true.first[i], true.first[i+1])]])
    cif = CIF.replace("0.5 0.5 0.52 1 0.4", "0.5 0.5 0.51 1 0.4")
    here = make(cif=cif, refine_mode='BD', atomic_sites=[2],
                initial_thickness=350.0, final_thickness=501.0,
                delta_thickness=50.0, orientation_window=15, fit_frames=1,
                frame_error=0.01)
    data = cred.run(here)
    rc = here[6]
    assert abs(rc.refined_thickness - 430) < 10
    assert abs(rc.best_var[0] - 0.52) < 0.002 and abs(rc.best_var[1] - 0.4) < 0.05
    assert np.allclose(data.blur, (0.03, 0.25, 0.4), atol=(0.008, 0.06, 0.08))
    assert len(data.simulated) == len(data.hkl) == len(rc.pattern_fom)
    error = np.abs(cred.bragg_error(here[0], here[4], data)[0])
    assert np.median(error) < 0.01
    assert "R of the curves" in capsys.readouterr().out
    folder = os.path.join(rc.path, sim.output_names(here[0], rc)[1])
    table = np.loadtxt(next(os.path.join(folder, f) for f in os.listdir(folder)
                            if f.endswith("curves.txt")))
    assert np.abs(table[:, 4] - table[:, 6]).sum() < 0.1 * np.abs(table[:, 4]).sum()


def test_thickness_derivatives(make):
    here = make(refine_mode='D', thickness_spread=0.15)
    prepared(here)
    data = crossings(here, empty_data(here))
    b = here[6].refined_variable
    _, easy = cred.simulate_at(here, data, b, 400.0, 0.15)
    for k, d in enumerate(((2.0, 0.0), (0.0, 0.005))):
        more, less = (cred.simulate_at(here, data, b, 400.0 + x * d[0],
                                       0.15 + x * d[1])[0] for x in (1, -1))
        difference = (more - less) / (2 * sum(d))
        assert np.allclose(easy[k], difference,
                           atol=0.02 * np.abs(difference).max())


def test_cred_refinement(make, tmp_path, capsys):
    """
    Known answer: coordinates, B, thickness and the wobble of the stage are
    found from data with noise.  All results are written.
    """
    simulated_data(make, tmp_path, wobble(), noise=0.1, thickness=430.0)
    cif = CIF.replace("0.5 0.5 0.52 1 0.4", "0.5 0.5 0.505 1 0.4").replace(
        "0.5 0.5 0.03 1 0.8", "0.5 0.5 0.045 1 0.8")
    here = make(cif=cif, refine_stages=['D', 'BD'], refine_mode='D',
                atomic_sites=[2, 3], initial_thickness=300.0,
                final_thickness=601.0, delta_thickness=50.0,
                orientation_window=15)
    data = cred.run(here)
    basis, rc = here[1], here[6]
    assert len(data.hkl) > 100
    assert abs(rc.refined_thickness - 430) < 10
    right = [0.52, 0.03, 0.4, 0.8]
    for value, sigma, true in zip(rc.best_var, rc.refined_variable_sigma, right):
        assert abs(value - true) < max(5 * sigma, 0.02 * true)
    assert abs(basis.atom_position[2, 2] - 0.52) < 0.002
    assert rc.best_fit < 0.005 and len(rc.stages) == 2
    assert rc.stages[1].gain > 2 * rc.stages[1].gain_error
    folder = os.path.join(rc.path, sim.output_names(here[0], rc)[1])
    for name in ("report.pdf", "reflections.txt", "orientation.txt",
                 "curves.txt", "refined.cif", "result.json"):
        assert any(f.endswith(name) for f in os.listdir(folder)), name
    table = np.loadtxt(next(os.path.join(folder, f) for f in os.listdir(folder)
                            if f.endswith("reflections.txt")))
    assert np.median(np.abs(table[:, 4] - table[:, 5])) < 0.2  # frames
    assert "mosaic spread" in capsys.readouterr().out


def test_cred_spread_of_thickness(make, tmp_path):
    """data from a crystal with two thicknesses need a spread"""
    here = prepared(make())
    simulated_data(make, tmp_path, thickness=300.0)
    first = cred.read_profiles(tmp_path / "curves.dat")
    simulated_data(make, tmp_path, thickness=600.0)
    second = cred.read_profiles(tmp_path / "curves.dat")
    write_profiles(tmp_path / "curves.dat", [
        (h, a[:, 0].astype(int), a[:, 1] + b[:, 1], a[:, 2])
        for (h, a), (_, b) in zip(first, second)])
    foms = []
    for spread in (0.0, 0.2):
        here = make(refine_mode='D', thickness_spread=spread, atomic_sites=[2],
                    initial_thickness=450.0)
        prepared(here)
        data = cred.load(here[0], here[4], here[6])
        cred.start_refinement(here, data)
        cred.refine(here, data)
        foms.append(here[6].best_fit)
    assert foms[1] < 0.5 * foms[0], foms
    assert 0.2 < here[6].thickness_spread < 0.45


def test_beam_directions():
    """weights for a Lorentzian, and the derivative for its width"""
    tilts = cred.beam_tilts(0.02)
    assert len(tilts) == 9 and np.allclose(tilts, -tilts[::-1])
    many = beam_directions(0.03, 20000)
    for f in (np.ones_like, np.abs, lambda x: np.cos(300 * x)):
        values = f(tilts)  # linear in between, constant outside
        weight, change = cred.tilt_weights(tilts, 0.03)
        assert np.isclose(weight @ values, np.interp(many, tilts, values).mean(),
                          rtol=1e-3)
        more, less = (cred.tilt_weights(tilts, x)[0] @ values
                      for x in (0.0301, 0.0299))
        assert np.isclose(change @ values, (more - less) / 0.0002, rtol=1e-3,
                          atol=1e-9)
    assert cred.beam_tilts(0).tolist() == [0]
    assert cred.tilt_weights(np.zeros(1), 0)[0].tolist() == [1]


def test_tilt_of_the_beam(make):
    """the same as a turn of the crystal, for a list of tilts"""
    here = prepared(make())
    data = crossings(here, empty_data(here))
    tilts = np.radians([-0.05, 0.0, 0.1])
    together = cred.simulate(here, data, 400.0, 1.0, tilts)[:, 0]
    blocks = data.blocks
    for tilt, one in zip(tilts, together):
        data.turn[:, 1] = tilt
        data.blocks = blocks
        separate = cred.simulate(here, data, 400.0)[0]
        # beams treated as a perturbation are only correct to first order
        assert np.abs(one - separate).max() < 0.01 * separate.max()
    assert np.abs(together[0] - together[2]).max() > 0.01 * together.max()


def test_beam_spread_is_found(make, tmp_path):
    """the width of the beam directions is refined with thickness and B"""
    simulated_data(make, tmp_path, beam=0.06)
    foms = []
    for beam in (0.0, 0.02):
        here = make(refine_mode='D', atomic_sites=[2], beam_spread=beam,
                    initial_thickness=390.0)
        prepared(here)
        data = cred.load(here[0], here[4], here[6])
        cred.start_refinement(here, data)
        cred.refine(here, data)
        foms.append(here[6].best_fit)
    rc = here[6]
    assert foms[1] < 0.3 * foms[0], foms
    assert abs(rc.beam_spread - 0.06) < 0.008 and rc.beam_sigma < 0.01
    assert abs(rc.refined_thickness - 400) < 4


def test_cred_charge(make, tmp_path):
    """charge transfer from strontium to oxygen is found"""
    def ions(here):
        here[1].pv[2] -= 0.8
        here[1].pv[4] += 0.4

    options = dict(scatter_factor_method=4, atomic_sites=[2, 4])
    simulated_data(make, tmp_path, change=ions, **options)
    here = prepared(make(refine_mode='J', **options))
    basis, rc = here[1], here[6]
    neutral = np.copy(basis.pv)
    data = cred.load(here[0], here[4], rc)
    cred.start_refinement(here, data)
    cred.refine(here, data)
    assert list(rc.refined_variable_type) == [51]
    assert np.isclose(basis.pv[2] - neutral[2], -0.8, atol=0.05)
    assert np.isclose(basis.pv[4] - neutral[4], 0.4, atol=0.03)


def test_cred_charge_of_groups(make, tmp_path, capsys):
    """one scale for assumed charges, and one kappa for each element"""
    def ions(here):
        here[1].pv += 0.6 * np.array([0, 0, -2, 2/3, 2/3])
        here[1].kappa[[3, 4]] = 0.96

    options = dict(scatter_factor_method=4, atomic_sites=[2, 3, 4])
    simulated_data(make, tmp_path, change=ions, **options)
    here = make(refine_stages=['K', 'JK'], refine_mode='K', same_kappa=1,
                charge_groups=[{2: 2, 3: -2/3, 4: -2/3}],
                orientation_window=15, initial_thickness=390.0, **options)
    cred.run(here)
    basis, rc = here[1], here[6]
    assert rc.stages[1].labels == ["scale of charges " + " ".join(
        basis.atom_label[k] for k in (2, 3, 4)), "Ti1 kappa", "O kappa"]
    sigma = rc.refined_variable_sigma
    assert np.all(np.abs(rc.best_var - [0.6, 1, 0.96]) < 3 * sigma)
    assert sigma[0] < 0.1 and sigma[2] < 0.01
    assert rc.stages[1].gain > 3 * rc.stages[1].gain_error
    # all charges follow from one variable
    assert np.allclose(rc.charge_sigma[2:] / rc.refined_variable_sigma[0],
                       [2, 2/3, 2/3], rtol=1e-3)
    assert "Charges of the atoms and of the groups" in capsys.readouterr().out


def test_cred_structure_factors(make, tmp_path):
    """mode A: not limited to one zone"""
    def change(here):
        here[0].structure_factors = pot.unique_groups(
            here[0], [(1, 0, 0), (1, 0, 1)])
        v = pot.coefficients(here[0], here[1], here[6],
                             np.array([(1, 0, 0), (1, 0, 1)]))
        for g, x in zip(here[0].structure_factors, v * [1.05, 0.96]):
            g.amplitude, g.phase = abs(x), np.degrees(np.angle(x))

    simulated_data(make, tmp_path, change=change)
    here = prepared(make(refine_mode='A', ug_list=[[1, 0, 0], [1, 0, 1]]))
    xtal, basis, rc = here[0], here[1], here[6]
    start = [g.amplitude for g in xtal.structure_factors]
    data = cred.load(xtal, here[4], rc)
    cred.start_refinement(here, data)
    cred.refine(here, data)
    found = [g.amplitude / s for g, s in zip(xtal.structure_factors, start)]
    assert np.allclose(found, [1.05, 0.96], atol=0.004)
    # no two beams of these data are 001 apart
    here = prepared(make(refine_mode='A', ug_list=[[1, 0, 0], [0, 0, 1]]))
    cred.start_refinement(here, data)
    cred.refine(here, data)
    assert "no effect" in here[6].warnings[-1] and "0 0 1" in here[6].warnings[-1]
    rc.no_of_ugs, rc.ug_list = 8, []
    groups = pot.choose_groups(xtal, basis, rc)
    assert np.linalg.matrix_rank([g.hkl for g in groups]) == 3


def test_only_the_pets_file(make, tmp_path):
    """without rocking curves, the virtual frames in the .cif_pets are used"""
    here = prepared(make(cred_profiles=''))
    true = crossings(here, empty_data(here), half=8)
    rows = cred.simulate(here, true, 400.0)[0].astype(float)
    merged, reflections = 13, []
    for i, h in enumerate(true.hkl):
        k = slice(true.first[i], true.first[i+1])
        for z in range(N_FRAMES - merged + 1):
            inside = (true.frame[k] >= z) & (true.frame[k] < z + merged)
            if inside.sum() == merged:
                reflections.append((*h, 1e6 * rows[k][inside].sum(), 1.0, z + 1))
    write_pets(tmp_path / "data.cif_pets", reflections, merged=merged)
    data = cred.load(here[0], here[4], here[6])
    assert len(data.hkl) > 0.8 * len(true.hkl)
    assert np.all(np.diff(data.first) == merged)
    compare = cred.Comparison(data, here[6])
    now = data.total(cred.simulate(here, data, 400.0)[0].astype(float))
    assert compare.r_factors(now)[0] < 0.01


def test_cred_simulation_only(make, tmp_path, capsys):
    simulated_data(make, tmp_path)
    here = make(final_thickness=501.0, initial_thickness=300.0,
                delta_thickness=50.0)
    data = cred.run(here)
    assert here[6].refined_thickness == 400
    # not zero, because multiple scattering moves the centres of the curves and
    # with them the orientation that is found.  It is with the right one
    compare = cred.Comparison(data, here[6])
    assert compare.misfit(data.simulated).mean() < 2e-3
    data.turn[:] = 0
    data.blocks = None  # the beams were chosen for the other orientation
    right = data.total(cred.simulate(here, data, 400.0)[0].astype(float))
    assert compare.misfit(right).mean() < 1e-6


def test_plot_of_all_curves(make, tmp_path):
    """every reflection is in the .pdf, also those that were not used"""
    true = simulated_data(make, tmp_path)
    curves = [(true.hkl[i], true.frame[k], true.counts[k], true.error[k])
              for i in range(len(true.hkl))
              for k in [slice(true.first[i], true.first[i+1])]]
    # one that ends at its maximum
    hkl, frame, counts, error = curves[0]
    curves[0] = (hkl, frame, 4.0**np.arange(len(frame)), error)
    write_profiles(tmp_path / "curves.dat", curves)
    here = make(plot_curves='frame')
    data = cred.run(here)
    n = len(curves)
    assert len(data.left_out) == 1 and len(data.hkl) == n - 1
    assert data.left_out[0][0] == "incomplete"
    assert np.array_equal(data.left_out[0][1], hkl)
    compare = cred.Comparison(data, here[6])
    found = {order: report.curve_order(data, compare, order)
             for order in report.CURVE_ORDERS}
    for x in found.values():
        assert sorted(x) == list(range(n - 1))
    assert np.all(np.diff(data.centre[found['frame']]) >= 0)
    assert np.all(np.diff(compare.measured[found['intensity']]) <= 0)
    assert np.all(np.diff(compare.misfit(data.simulated)[found['misfit']]) <= 0)
    indices = data.hkl[found['hkl']].tolist()
    assert indices == sorted(indices)
    folder = os.path.join(here[6].path, sim.output_names(here[0], here[6])[1])
    path = next(os.path.join(folder, f) for f in os.listdir(folder)
                if f.endswith("rocking_curves.pdf"))
    with open(path, "rb") as file:
        assert file.read().count(b"/Type /Page ") == -(-n // 40)
    with pytest.raises(ValueError, match="plot_curves"):
        make(plot_curves='size')


# ---------------------------------------------------------------------------
# detector frames
# ---------------------------------------------------------------------------
PIXEL = 0.0075  # 1/Angstrom
SPOT = 1.2  # pixels, standard deviation


def detector_position(g, frame):
    """mirror image, rotation axis at 62 degrees, centre that moves"""
    c, s = np.cos(np.radians(62)), np.sin(np.radians(62))
    t = np.asarray(frame) / N_FRAMES
    centre = np.column_stack((163.3 + 1.5 * t, 148.6 - 1.0 * t**2))
    return centre + g[:, :2] / (2 * np.pi * PIXEL) @ np.array([[c, s], [s, -c]]).T


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """the data are simulated once, returns a folder and the true data"""
    folder = tmp_path_factory.mktemp("frames")
    return folder, write_frames(make_in(folder), folder)


def copy_frames(recorded, tmp_path):
    """the recorded data in the folder of a test, returns the true data"""
    folder, true = recorded
    for name in ("frames.npy", "curves.dat", "data.cif_pets"):
        shutil.copy(folder / name, tmp_path)
    return true


def write_frames(make, tmp_path, counts=2e4):
    """
    Frames with counting noise, a direct beam and a steep background, and
    starting intensities with large errors.  Returns the true data.
    """
    data = simulated_data(make, tmp_path, turn=wobble(), blur=0.05,
                          cred_frames='frames.npy', pixel_size=PIXEL)
    here = prepared(make())
    curves = cred.read_profiles(tmp_path / "curves.dat")
    data.counts = np.maximum(np.concatenate([c[:, 1] for _, c in curves]), 0)
    data.counts *= counts / np.median(data.total(data.counts))
    y, x = np.mgrid[:300, :320]
    rng = np.random.default_rng(5)
    g = cred.deviation(here[0], here[4], data, data.hkl[data.reflection],
                       data.frame)[1]
    position = detector_position(g, data.frame)
    stack = np.zeros((N_FRAMES, 300, 320), dtype=np.uint32)
    for f in range(N_FRAMES):
        centre = detector_position(np.zeros((1, 3)), [f])[0]
        r = np.hypot(x - centre[0], y - centre[1])
        image = 2 + 300 / (1 + (r / 12)**2) + 5e4 * np.exp(-r**2 / 8)
        for i in np.flatnonzero(data.frame == f):
            a, b = position[i]
            i0, j0 = int(b), int(a)
            if not (10 < i0 < 289 and 10 < j0 < 309):
                continue
            part = np.s_[i0-9:i0+11, j0-9:j0+11]
            image[part] += data.counts[i] / (2 * np.pi * SPOT**2) * np.exp(
                -((x[part] - a)**2 + (y[part] - b)**2) / (2 * SPOT**2))
        stack[f] = rng.poisson(image)
    np.save(tmp_path / "frames.npy", stack)
    # as from an integration with a wrong size
    wrong = rng.uniform(0.5, 1, len(data.hkl))
    write_profiles(tmp_path / "curves.dat", [
        (data.hkl[i], data.frame[k], wrong[i] * data.counts[k] + 1,
         np.ones(k.stop - k.start))
        for i in range(len(data.hkl))
        for k in [slice(data.first[i], data.first[i+1])]])
    return data


def matching(data, true):
    """pairs of the same reflection, in the same part of the rotation"""
    return np.array([(i, j) for i in range(len(data.hkl)) for j in np.flatnonzero(
        np.all(true.hkl == data.hkl[i], axis=1)
        & (np.abs(true.centre - data.centre[i]) < 5))])


def test_integration_of_frames(recorded, make, tmp_path, capsys):
    true = copy_frames(recorded, tmp_path)
    here = prepared(make(cred_frames='frames.npy', pixel_size=PIXEL))
    data = cred.load(here[0], here[4], here[6])
    out = capsys.readouterr().out
    assert "mirror image" in out
    assert abs(float(re.search(r"axis at ([\d.]+)", out)[1]) - 62) < 0.05
    pairs = matching(data, true)
    # the simulation of a reflection is for the same frames too
    expected = np.array([sum(
        true.counts[k] for k in range(true.first[j], true.first[j+1])
        if true.frame[k] in data.frame[data.first[i]:data.first[i+1]])
        for i, j in pairs])
    found = data.total(data.counts)[pairs[:, 0]]
    sigma = np.sqrt(data.total(data.error**2))[pairs[:, 0]]
    assert len(pairs) > 0.8 * len(true.hkl) and len(pairs) > 100
    # nothing is found where there is no spot
    assert len(data.hkl) - len(pairs) <= 0.02 * len(data.hkl)
    part = np.median(found / expected)
    assert 0.88 < part < 0.97  # radius for 93%
    # no more scatter than the counting errors, and 1% for the edge
    pull = (found - part * expected) / np.hypot(sigma, 0.01 * found)
    assert 0.6 < np.std(pull) < 1.4 and np.abs(np.mean(pull)) < 0.3
    # the file that is written has the same data
    path = [os.path.join(a, f) for a, _, c in os.walk(tmp_path) for f in c
            if f.endswith("_profiles.dat")]
    here = prepared(make(cred_profiles=path[0]))
    again = cred.load(here[0], here[4], here[6])
    assert np.array_equal(again.hkl, data.hkl)
    assert np.array_equal(again.frame, data.frame)
    assert np.allclose(again.counts, data.counts, atol=1e-3)
    assert np.allclose(again.centre, data.centre, atol=1e-3)


def test_wrong_frames(recorded, make, tmp_path):
    copy_frames(recorded, tmp_path)
    for change, message in ((dict(pixel_size=0.0), "pixel_size is needed"),
                            (dict(pixel_size=1.3 * PIXEL), "calculated positions"),
                            (dict(cred_frames='none*.tif'), "no frames")):
        here = prepared(make(**{**dict(cred_frames='frames.npy',
                                       pixel_size=PIXEL), **change}))
        with pytest.raises(ValueError, match=message):
            cred.load(here[0], here[4], here[6])
    stack = np.load(tmp_path / "frames.npy")
    np.save(tmp_path / "short.npy", stack[:-1])
    here = prepared(make(cred_frames='short.npy', pixel_size=PIXEL))
    with pytest.raises(ValueError, match="299 frames"):
        cred.load(here[0], here[4], here[6])


def test_reading_tif_frames(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    images = np.random.default_rng(0).integers(0, 900, (12, 20, 30)).astype(np.int32)
    for i, image in enumerate(images):
        tifffile.imwrite(tmp_path / f"a_{i+1:04d}.tif", image)
    for largest in (3e9, 0):  # in memory or not
        frames = fr.Frames(str(tmp_path / "a_*.tif"), largest)
        assert len(frames) == 12 and frames.shape == (20, 30)
        assert np.array_equal(np.array([frames[i] for i in range(12)]), images)
        assert np.array_equal(frames[3], images[3])


def test_background_with_other_spots():
    y, x = np.mgrid[-14:15, -14:15]
    away = np.tile(x.astype(float), (200, 1, 1))
    truth = 20 - 1.5 * x + 0.05 * x**2
    boxes = np.random.default_rng(1).poisson(np.tile(np.maximum(truth, 0), (200, 1, 1))
                                             ).astype(float)
    boxes[:, 20:25, 14:18] += 500  # a strong spot on the ring
    ring = (np.hypot(x, y) > 5) & (np.abs(x) < 5)
    c, _, _ = fr.background(boxes, np.tile(ring, (200, 1, 1)), away)
    assert np.abs(c[:, 0].mean() - 20) < 0.4


def test_modes_not_for_cred(make):
    with pytest.raises(ValueError, match="LACBED"):
        make(refine_mode='BH')
    with pytest.raises(ValueError, match="LACBED"):
        make(refine_mode='D', refine_stages=['D', 'T'])


def test_cred_needs_no_hkl(make, tmp_path):
    here = make()
    assert not (tmp_path / "felix.hkl").exists()
    assert st.variable_names(here[1], here[6])[0] == []


# ---------------------------------------------------------------------------
# several data sets
# ---------------------------------------------------------------------------
def test_settings_of_several_data_sets(make):
    rc = make(cred_file=['a', 'b'], cred_profiles='c', pixel_size=[0.01, 0.02],
              initial_thickness=[100.0, 300.0], final_thickness=[201.0, 301.0],
              delta_thickness=50.0, beam_centre=[(1.0, 2.0), (3.0, 4.0)],
              beam_spread=0.01)[6]
    a, b = rc.data_sets
    assert (a["cred_file"], b["cred_file"], rc.cred_file) == ('a', 'b', 'a')
    assert a["cred_profiles"] == b["cred_profiles"] == 'c'
    assert b["pixel_size"] == 0.02 and b["beam_centre"] == (3.0, 4.0)
    assert np.allclose(rc.thickness, (100, 150, 200))
    here = make(cred_file=['a', 'b'], initial_thickness=[100.0, 300.0],
                beam_centre=(1.0, 2.0))
    sets = joint.separate(here)
    assert [h[6].data_number for h in sets] == [1, 2]
    assert sets[1][6].thickness[0] == 300 and sets[1][6].beam_centre == (1.0, 2.0)
    assert sets[1][1] is not here[1] and sets[1][6].warnings is here[6].warnings
    with pytest.raises(ValueError, match="2 data sets"):
        make(cred_file=['a', 'b'], pixel_size=[1.0, 2.0, 3.0])
    here = make(cred_file=['a'])
    assert here[6].data_sets is None and here[6].cred_file == 'a'
    assert joint.separate(here)[0] is here


def two_data_sets(make, tmp_path, **settings):
    """
    data of two crystals with the same structure, but a different thickness and
    B of atom 2 (0.4 and 0.9), and another wobble of the stage
    """
    def warmer(here):
        here[1].u_aniso[2] = px.isotropic_u(here[0], 0.9 / (8 * np.pi**2))
    simulated_data(make, tmp_path, None, 0.1, 430.0, warmer, **settings)
    shutil.copy(tmp_path / "curves.dat", tmp_path / "second.dat")
    simulated_data(make, tmp_path, wobble(), 0.1, 300.0, **settings)


TOGETHER = dict(cred_file=['data.cif_pets'] * 2,
                cred_profiles=['curves.dat', 'second.dat'], atomic_sites=[2],
                initial_thickness=[250.0, 350.0], final_thickness=[351.0, 501.0],
                delta_thickness=50.0, orientation_window=15)


def test_joint_refinement(make, tmp_path, capsys):
    """known answer: one coordinate, two thicknesses and two B"""
    two_data_sets(make, tmp_path)
    cif = CIF.replace("0.5 0.5 0.52 1 0.4", "0.5 0.5 0.51 1 0.6")
    here = make(cif=cif, refine_stages=['D', 'BD'], refine_mode='D',
                plot_curves='misfit', **TOGETHER)
    data = cred.run(here)
    basis, rc = here[1], here[6]
    assert list(rc.variable_data) == [0, 1, 2] and len(data) == 2
    names, keys = st.variable_names(basis, rc)
    assert names[1].endswith("B, data 1") and names[2].endswith("B, data 2")
    assert len(set(keys)) == 3
    for value, sigma, true in zip(rc.best_var, rc.refined_variable_sigma,
                                  (0.52, 0.4, 0.9)):
        assert abs(value - true) < max(5 * sigma, 0.02 * true)
    assert len(rc.pattern_fom) == sum(len(d.hkl) for d in data)
    weight = here[5].weight
    assert np.isclose(weight.sum(), 1)
    assert np.isclose(weight @ rc.pattern_fom, rc.best_fit)
    assert len(rc.stages) == 2
    # each data set fits as well as on its own
    for n, share in enumerate((slice(0, len(data[0].hkl)),
                               slice(len(data[0].hkl), None))):
        alone = make(cif=cif, refine_mode='BD', **{
            k: v[n] if isinstance(v, list) and k != "atomic_sites" else v
            for k, v in TOGETHER.items()})
        cred.run(alone)
        assert rc.pattern_fom[share].mean() < 1.05 * alone[6].best_fit + 1e-4
    # the structure for all has the B of the first data set
    b = px.equivalent_b(here[0], basis.u_aniso)
    assert np.isclose(b[2], rc.best_var[1])
    name, folder = sim.output_names(here[0], rc)
    for n, true in ((1, 0.4), (2, 0.9)):
        for end in ("reflections.txt", "orientation.txt", "curves.txt",
                    "rocking_curves.pdf", "refined.cif"):
            assert os.path.exists(os.path.join(folder, f"{name}_{n}_{end}")), end
        with open(os.path.join(folder, f"{name}_{n}_refined.cif"),
                  encoding="utf-8") as file:
            atom = [x.split() for x in file if x.startswith(basis.atom_label[2]
                                                            + " ")][0]
        assert any(abs(float(re.sub(r"\(.*", "", x)) - true) < 0.05
                   for x in atom[7:] if re.match(r"[\d.]+", x)), atom
    for end in ("report.pdf", "refined.cif", "result.json"):
        assert os.path.exists(os.path.join(folder, f"{name}_{end}"))
    text = capsys.readouterr().out
    assert "Data set 2 of 2" in text and "B_iso, data 2" in text
    # thicknesses of both, from the last lines of the refinement
    found = re.findall(r"Data set \d\n  Thickness ([\d.]+)", text)[-2:]
    assert np.allclose(np.array(found, dtype=float), (30, 43), atol=1)


def test_joint_refinement_of_the_same_data(make, tmp_path):
    """
    Two copies of a data set give the result of one.  They are equivalent
    reflections, so the uncertainties are not smaller.
    """
    simulated_data(make, tmp_path, noise=0.2)
    shutil.copy(tmp_path / "curves.dat", tmp_path / "second.dat")
    results = []
    for settings in (dict(), dict(cred_file=['data.cif_pets'] * 2, separate_b=0,
                                  cred_profiles=['curves.dat', 'second.dat'])):
        here = make(refine_mode='BD', atomic_sites=[2, 3],
                    initial_thickness=380.0, **settings)
        cred.run(here)
        results.append(here[6])
    one, two = results
    assert np.all(two.variable_data == np.zeros(4)) and two.n_variables == 4
    assert np.allclose(one.best_var, two.best_var,
                       atol=0.1 * one.refined_variable_sigma.min())
    assert np.isclose(one.best_fit, two.best_fit, rtol=1e-3)
    assert np.allclose(one.refined_variable_sigma, two.refined_variable_sigma,
                       rtol=0.1)


def test_joint_equations(make, tmp_path):
    """
    The matrix and vector of all data sets agree with finite differences of the
    figure of merit, also for single frames and a range of beam directions
    """
    two_data_sets(make, tmp_path)
    here = make(refine_mode='BD', fit_frames=1, beam_spread=[0.02, 0.0],
                **{**TOGETHER, "initial_thickness": [310.0, 420.0],
                   "final_thickness": [310.0, 420.0]})
    sets = []
    for h in joint.separate(here):
        prepared(h)
        data = cred.load(h[0], h[4], h[6])
        data.select(cred.usable(data))
        sets.append((h, data))
    here[6].stages = []
    cred.start_together(here, sets)
    values = here[6].refined_variable
    for _, data in sets:  # the simulated curves have no bent part
        data.blur = (0.02, 0.1, 0.3)
    parts = [cred.Part(h, d, values, share) for (h, d), share in
             zip(sets, (0.3, 0.7))]
    parts[0].place = np.array([3, 5, 6, 7, 8])
    parts[1].place = np.array([4, 9, 10, 11])
    for p in parts:
        p.find_derivatives(values)
    assert np.all(parts[0].raw[2] == 0) and np.all(parts[1].raw[1] == 0)
    matrix, vector = cred.all_equations(parts, 12)
    assert np.allclose(matrix, matrix.T) and np.all(np.diag(matrix) > 0)
    assert matrix[1, 2] == 0 and matrix[3, 4] == 0  # only one data set each
    slope = -2 * vector.sum(axis=0)

    def fom(step):
        return sum(p.share * p.misfit(p.simulate(values + step[:3], p.moved(
            step))[0]).mean() for p in parts)
    # variables, both thicknesses and the width of the beam in the first
    for i, d in ((0, 2e-4), (1, 0.01), (2, 0.01), (3, 1.0), (4, 1.0), (5, 1e-3)):
        step = np.zeros(12)
        step[i] = d
        difference = (fom(step) - fom(-step)) / (2 * d)
        assert np.isclose(slope[i], difference, rtol=0.15,
                          atol=0.02 * np.sqrt(matrix[i, i])), i
