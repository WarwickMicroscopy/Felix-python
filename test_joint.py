# -*- coding: utf-8 -*-
"""
Tests of the joint refinement of several sets of LACBED patterns, with data
simulated for known structures.  Those for cRED data are in test_cred.py
"""
import os
import numpy as np
import pytest
from pylix_modules import joint
from pylix_modules import pylix as px
from pylix_modules import simulate as sim
from test_felix import make  # noqa: F401, a fixture

HKL = ("[0, 0, 1]\n[0, 0, -1]\n[0, 0, 2]\n[0, 1, 0]\n[0, 1, 1]\n[0, 2, 0]\n",
       "[0, 0, 1]\n[0, 0, -1]\n[0, 0, 2]\n[1, -1, 0]\n[1, -1, 1]\n[2, -2, 0]\n")
# two zone axes, and another thickness, convergence angle and blur
ZONES = dict(data_folders=['one', 'two'], atomic_sites=[2],
             incident_beam_direction=[[1, 0, 0], [1, 1, 0]],
             normal=[[1, 0, 0], [1, 1, 0]], convergence_angle=[0.6, 0.55],
             image_processing=1, blur_radius=[0.7, 0.9],
             initial_thickness=[530.0, 430.0])


def write_lists(tmp_path):
    """felix.hkl for each data set"""
    for name, text in zip(('one', 'two'), HKL):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "felix.hkl").write_text(text)


def simulated_sets(make, tmp_path, monkeypatch, b=(0.4, 0.9), z=0.512,
                   noise=2e4, **settings):
    """
    Patterns with noise for z of Ti, and its B in each data set.  They replace
    those that are read from files.
    """
    write_lists(tmp_path)
    here = make(**{**ZONES, **settings})
    data = []
    for k, h in enumerate(joint.separate(here)):
        xtal, basis, rc = h[0], h[1], h[6]
        basis.atom_position[2, 2] = z
        basis.u_aniso[2] = px.isotropic_u(xtal, b[k] / (8 * np.pi**2))
        sim.simulate(*h)
        image = sim.processed_simulation(h[5], rc, 0)
        data.append(np.random.default_rng(k).poisson(
            np.maximum(image, 0) * np.broadcast_to(noise, 2)[k] + 10).astype(float))

    def load(bloch, cbed, rc, turn=None, xtal=None):
        cbed.lacbed_expt_raw = np.copy(data[max(rc.data_number - 1, 0)])
        return bloch.n_out
    monkeypatch.setattr(sim, "load_experiment", load)
    return data


def test_settings(make, tmp_path):
    """each data set has its own beam direction, patterns and settings"""
    write_lists(tmp_path)
    here = make(**ZONES)
    one, two = joint.separate(here)
    assert [h[6].data_number for h in (one, two)] == [1, 2]
    assert two[6].convergence_angle == 0.55 and two[6].thickness[0] == 430
    assert np.allclose(two[6].incident_beam_direction, (1, 1, 0))
    assert [0, 1, 0] in np.array(one[3].input_hkls).tolist()
    assert [1, -1, 0] in np.array(two[3].input_hkls).tolist()
    # the beam is along z of the microscope in both
    for h, direction in ((one, (1, 0, 0)), (two, (1, 1, 0))):
        x = np.column_stack((h[0].a_vec_m, h[0].b_vec_m, h[0].c_vec_m)) @ direction
        assert np.allclose(x[:2], 0, atol=1e-9) and x[2] > 0
    one[6].thickness_gradient[0] = 5
    assert two[6].thickness_gradient[0] == 0
    # patterns are looked for in the folder of the data set
    for name, g in (("one", "+0+1+0"), ("two", "+1-1+0")):
        folder = tmp_path / name / "DM3_36x36"
        folder.mkdir()
        (folder / f"STO_{g}.dm3").write_text("")
    assert list(sim.find_experiment(one[6])) == [(0, 1, 0)]
    assert list(sim.find_experiment(two[6])) == [(1, -1, 0)]
    # one folder is not a joint refinement
    assert make(data_folders=['two'])[6].data_sets is None


@pytest.mark.parametrize("change, message", [
    (dict(cred_file='a.cif_pets'), "can't be refined together"),
    (dict(cred_file=['a.cif_pets', 'b.cif_pets']), "can't be refined together"),
    (dict(convergence_angle=[0.6, 0.6, 0.6]), "2 data sets in data_folders"),
    (dict(refine_mode='A'), "Refine modes A"),
    (dict(ecp=1), "ecp = 0")])
def test_wrong_settings(make, tmp_path, change, message):
    """mixtures of LACBED and cRED data and other mistakes are refused"""
    write_lists(tmp_path)
    with pytest.raises(ValueError, match=message):
        make(**{**ZONES, **change})


def test_which_variables_are_shared(make, tmp_path):
    """variables of the experiment are separate, those of the crystal are not"""
    write_lists(tmp_path)
    rc = make(refine_mode='BDHIT', **ZONES)[6]
    found = list(zip(rc.refined_variable_type, rc.variable_data))
    assert found == [(20, 0), (22, 1), (40, 1), (41, 0), (42, 1), (43, 1),
                     (22, 2), (40, 2), (42, 2), (43, 2)]
    rc = make(refine_mode='BDHI', separate_b=0,
              accelerating_voltage_kv=[200.0, 200.5], **ZONES)[6]
    found = list(zip(rc.refined_variable_type, rc.variable_data))
    assert found == [(20, 0), (22, 0), (40, 1), (41, 1), (40, 2), (41, 2)]


def test_joint_refinement(make, tmp_path, monkeypatch, capsys):
    """known answer, two zone axes, with all output"""
    simulated_sets(make, tmp_path, monkeypatch)
    here = make(refine_mode='B', refine_stages=['BH', 'BDH'], **{
        **ZONES, "initial_thickness": [470.0, 370.0],
        "final_thickness": [591.0, 491.0], "convergence_angle": [0.598, 0.552]})
    one, two = joint.run(here)
    basis, rc = here[1], here[6]
    # z, B and convergence angle of the first data set, and of the second
    assert list(rc.variable_data) == [0, 1, 1, 2, 2]
    correct = np.array([0.512, 0.4, 0.6, 0.9, 0.55])
    error = np.abs(rc.best_var - correct)
    assert np.all(error < 5 * rc.refined_variable_sigma + [2e-4, 0.02, 1e-4,
                                                          0.02, 1e-4])
    assert np.all(error < [0.001, 0.06, 0.001, 0.06, 0.001])
    assert abs(one[6].refined_thickness - 530) < 4
    assert abs(two[6].refined_thickness - 430) < 4
    # each has its own B, and the structure for all that of the first
    b = [px.equivalent_b(h[0], h[1].u_aniso)[2] for h in (here, one, two)]
    assert np.allclose(b, rc.best_var[[1, 1, 3]])
    assert np.allclose(one[1].atom_position, two[1].atom_position)
    assert np.allclose(one[1].atom_position, basis.atom_position)
    # the figure of merit is the mean for all patterns
    weight = here[5].weight
    assert np.isclose(weight.sum(), 1) and len(weight) == len(rc.pattern_fom)
    assert abs(weight @ rc.pattern_fom - rc.stages[-1].misfit) < 2e-4
    name, folder = sim.output_names(here[0], rc)
    for end in ("refined.cif", "result.json", "report.pdf", "1_refined.cif",
                "2_refined.cif", "1_thickness.png", "2_thickness.txt",
                "1_patterns.pdf", "2_fit.png"):
        assert os.path.getsize(os.path.join(folder, f"{name}_{end}")) > 100, end
    assert "Data set 2: figure of merit" in capsys.readouterr().out


def test_the_same_patterns_twice(make, tmp_path, monkeypatch):
    """
    The result is that of one data set.  The errors of the model are the same
    in both, so the uncertainties are not smaller.
    """
    same = {**ZONES, "incident_beam_direction": [1, 0, 0], "normal": [1, 0, 0],
            "convergence_angle": 0.6, "blur_radius": 0.7,
            "initial_thickness": 530.0, "separate_b": 0}
    data = simulated_sets(make, tmp_path, monkeypatch, b=(0.5, 0.5), **same)
    (tmp_path / "two" / "felix.hkl").write_text(HKL[0])
    data[1] = data[0]
    here = make(refine_mode='BD', **same)
    joint.run(here)
    alone = make(refine_mode='BD', **{**same, "data_folders": ['one']})
    sim.simulate(*alone)
    sim.load_experiment(*alone[4:])
    sim.start_refinement(alone)
    sim.refine_together(alone)
    two, one = here[6], alone[6]
    assert list(two.variable_data) == [0, 0]
    sigma = one.refined_variable_sigma
    assert np.all(np.abs(one.best_var - two.best_var) < 0.1 * sigma)
    assert np.allclose(sigma, two.refined_variable_sigma, rtol=0.1)


@pytest.fixture
def uneven(make, tmp_path, monkeypatch):
    """a function that refines good and bad data together"""
    simulated_sets(make, tmp_path, monkeypatch, noise=(2e4, 100), b=(0.5, 0.5))

    def refine(**settings):
        here = make(refine_mode='BD', separate_b=0, **{**ZONES, **settings})
        parts = joint.separate(here)
        for h in parts:
            sim.simulate(*h)
            sim.load_experiment(*h[4:])
        here[6].stages = []
        joint.start_patterns(here, parts)
        sim.refine_together(here, parts)
        return here, parts
    return refine


def test_weights_of_data_sets(uneven):
    """noisy patterns count less, and make the result better, not worse"""
    here, parts = uneven()
    equal, same = uneven(data_weighting=0)
    share = np.array([h[6].data_share for h in parts])
    expected = np.array([np.count_nonzero(h[5].weight) / h[6].best_fit
                         for h in parts])
    assert np.allclose(share, expected / expected.sum(), atol=0.031)
    assert share[0] > 0.8 and np.isclose(share.sum(), 1)
    assert np.isclose(here[5].weight.sum(), 1)
    assert np.isclose(same[0][6].data_share, np.count_nonzero(
        same[0][5].weight) / np.count_nonzero(equal[5].weight))
    assert np.all(here[6].refined_variable_sigma
                  < equal[6].refined_variable_sigma)
    assert np.all(np.abs(here[6].best_var - (0.512, 0.5))
                  < 5 * here[6].refined_variable_sigma + (2e-4, 0.01))


def test_equations(make, tmp_path, monkeypatch):
    """agree with the change of the figure of merit, for every parameter"""
    simulated_sets(make, tmp_path, monkeypatch)
    here = make(refine_mode='BDH', **{**ZONES, "initial_thickness":
                                      [533.0, 428.0]})
    parts = joint.separate(here)
    for h in parts:
        sim.simulate(*h)
        sim.load_experiment(*h[4:])
    here[6].stages = []
    joint.start_patterns(here, parts)
    values = np.array([0.513, 0.45, 0.601, 0.8, 0.551])
    sets = [sim.PatternSet(h, share) for h, share in zip(parts, (0.4, 0.6))]
    size = 7
    for k, p in enumerate(sets):
        p.here[5].distortion = np.zeros_like(p.here[5].distortion)
        p.here[6].thickness = np.array([(533.0, 428.0)[k]])
        p.here[6].best_t = 0
        p.start(values)
        n = len(p.shape)
        p.place = np.concatenate((np.arange(5), [5 + k], size + np.arange(n)))
        size += n
        p.find_derivatives(values)
    matrix, total, vector = sim.all_equations(sets, values, size)
    assert matrix[1, 3] == 0 and matrix[2, 4] == 0 and matrix[5, 6] == 0
    assert np.allclose(vector.sum(axis=0), total, atol=1e-9)

    def cost(step):
        return sum(p.share * p.trial(values + step[:5], step)[3][0] for p in sets)
    for i, d in enumerate((1e-4, 0.01, 1e-4, 0.01, 1e-4, 1.0, 1.0)):
        step = np.zeros(size)
        step[i] = d
        slope = (cost(step) - cost(-step)) / (2 * d)
        assert np.isclose(-total[i], slope, rtol=0.1,
                          atol=0.01 * np.sqrt(matrix[i, i])), i
