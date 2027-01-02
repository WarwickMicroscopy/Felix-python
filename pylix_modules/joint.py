# -*- coding: utf-8 -*-
"""
Several data sets of the same material, refined together: sets of LACBED
patterns (data_folders in felix.inp is a list) or cRED data sets (cred_file is a
list), not a mixture of the two.

There is one structure.  What belongs to the experiment (thickness, distortion,
convergence angle, blur, orientation ...) is different for each data set, and
also the displacement parameters if separate_b = 1.

data_settings    the settings of each data set, from the lists in felix.inp
separate         a copy of everything for each data set
share_variables  gives all of them the variables of a stage
run              everything for LACBED patterns (for cRED data see cred.run)

The least squares are in sim.refine_together and cred.refine.
"""
import copy
import os
import time
import numpy as np
from pylix_modules import corrected
from pylix_modules import figures
from pylix_modules import pylix as px
from pylix_modules import report
from pylix_modules import simulate as sim
from pylix_modules import strategy as st

# settings that can be a list with one value for each data set
FOR_EACH = ("initial_thickness", "final_thickness", "delta_thickness",
            "accelerating_voltage_kv",
            # cRED data
            "cred_file", "cred_profiles", "cred_frames", "pixel_size",
            "beam_centre", "spot_radius", "cred_resolution", "thickness_spread",
            "beam_spread",
            # LACBED patterns
            "incident_beam_direction", "x_direction", "normal",
            "convergence_angle", "image_radius", "image_binning", "blur_radius",
            "thickness_gradient", "background_order", "data_symmetry",
            "min_reflection_pool", "min_strong_beams", "accurate_beams")
# one of these is already a list
VECTORS = ("beam_centre", "incident_beam_direction", "x_direction", "normal",
           "thickness_gradient")
# what a stage of the refinement decides for all data sets
SHARED = ("refine_mode", "scatter_factor_method", "n_variables",
          "refined_variable_type", "refined_variable_scale",
          "refined_variable_sigma", "atom_refine_flag", "atom_refine_vec",
          "variable_data", "structure_factor_names", "neutral_atom",
          "neutral_group", "exchange")


def data_settings(rc):
    """
    Looks for several data sets: rc.cred_file or rc.data_folders is a list, and
    the other settings in FOR_EACH can be lists too.  Makes rc.data_sets, the
    settings of each data set, and leaves those of the first in rc.
    """
    if rc.data_folders and rc.cred_file:
        raise ValueError("LACBED patterns (data_folders) and cRED data (cred_file) "
                         "can't be refined together, use only one of them")
    if rc.data_folders and rc.ecp:
        raise ValueError("data_folders is for LACBED patterns, use ecp = 0")
    if isinstance(rc.data_folders, str):
        rc.data_folders = [rc.data_folders]
    patterns = len(rc.data_folders) > 0
    if not patterns and not isinstance(rc.cred_file, (list, tuple)):
        return
    source = "data_folders" if patterns else "cred_file"
    n = len(getattr(rc, source))
    if n == 0:
        raise ValueError("cred_file is an empty list")
    rc.data_sets = [dict(data_folder=rc.data_folders[k] if patterns else "")
                    for k in range(n)]
    for name in FOR_EACH:
        value = getattr(rc, name)
        several = isinstance(value, (list, tuple))
        if name in VECTORS:
            several = several and isinstance(value[0], (list, tuple))
        if several and len(value) != n:
            raise ValueError(f"{name} in felix.inp has {len(value)} values, but there "
                             f"are {n} data sets in {source}")
        for k, settings in enumerate(rc.data_sets):
            settings[name] = value[k] if several else value
    rc.update_from_dict(rc.data_sets[0])
    if n == 1:
        rc.data_sets = None
        return
    if patterns:
        used = set(rc.refine_mode).union(*rc.refine_stages)
        if used & set("AO"):
            raise ValueError("Refine modes A (structure factors) and O (number of "
                             "beams) are only for one set of patterns, not for "
                             "several data_folders")
        if rc.fix_along_beam and len({tuple(s["incident_beam_direction"])
                                      for s in rc.data_sets}) > 1:
            print("  fix_along_beam is not used: the data sets have different "
                  "beam directions")
            rc.fix_along_beam = 0


def read_patterns_list(hkl, rc):
    """reads felix.hkl, from the folder of the data set if there is one"""
    path = os.path.join(rc.path, rc.data_folder, "felix.hkl")
    px.read_hkl_file(hkl, path if os.path.exists(path) else
                     os.path.join(rc.path, "felix.hkl"))


def separate(here):
    """
    For each data set its own copy of everything, with its own settings.  The
    results of a refinement are the same, except what each data set has on its
    own.  With only one there is no copy.
    """
    rc = here[6]
    if rc.data_sets is None:
        return [here]
    result = []
    for k, settings in enumerate(rc.data_sets):
        mine = copy.copy(rc)  # the list of warnings is the same one
        mine.update_from_dict(settings)
        mine.data_number = k + 1
        sim.set_thickness(mine)
        xtal, basis, cell, hkl, bloch, cbed = (copy.deepcopy(x) for x in here[:6])
        if not mine.cred_file:
            if (2 * mine.image_radius) % mine.image_binning != 0:
                raise ValueError(f"{mine.set_name}image_binning must divide the "
                                 f"image size, {2*mine.image_radius} pixels")
            for name in VECTORS[1:]:
                setattr(mine, name, np.array(settings[name], dtype=float))
            px.reference_frames(xtal, cell, mine)
            read_patterns_list(hkl, mine)
        result.append((xtal, basis, cell, hkl, bloch, cbed, mine))
    return result


def own_value(here, i):
    """the value that variable i has in this data set, see st.set_up_variables"""
    xtal, basis, rc = here[0], here[1], here[6]
    typ, j = rc.refined_variable_type[i], rc.atom_refine_flag[i]
    if typ == 22:
        return px.equivalent_b(xtal, basis.u_aniso)[j]
    if 23 <= typ <= 28:
        return basis.u_aniso[j][((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                 (1, 2))[typ - 23]]
    return {40: rc.convergence_angle, 41: rc.accelerating_voltage_kv,
            42: rc.thickness_gradient[0], 43: rc.thickness_gradient[1],
            44: rc.blur_radius}[typ]


def share_variables(here, parts):
    """
    At the start of a stage: gives each data set (parts, see separate) the
    variables in here.  Those that are different for each data set start from
    the value it has now, and after the first stage its thickness too.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    values = np.array(rc.refined_variable, dtype=float)
    for h in parts:
        mine = h[6]
        for name in SHARED:
            setattr(mine, name, getattr(rc, name))
        h[0].structure_factors = copy.deepcopy(xtal.structure_factors)
        h[1].multiplicity = basis.multiplicity
        if rc.stages:  # continue from the stage before
            mine.thickness, mine.n_thickness = np.array([mine.refined_thickness]), 1
            h[4].strong_beam_indices = None
        for i in range(rc.n_variables):
            if rc.variable_data[i] == mine.data_number:
                values[i] = own_value(h, i)
    for h in [here, *parts]:
        h[6].refined_variable = np.copy(values)
        sim.update_variables(h[0], h[1], h[6])


def start_patterns(here, parts):
    """sim.start_refinement for several sets of LACBED patterns"""
    cbed, rc = here[5:]
    share_variables(here, parts)
    weights = []
    for h in parts:
        if not rc.stages:
            print(f"Data set {h[6].data_number}")
            st.enough_beams(h)
        sim.start_refinement(h)
        weights.append(h[5].weight * np.count_nonzero(h[5].weight))
    cbed.weight = np.concatenate(weights) / sum(w.sum() for w in weights)
    rc.fit_log, rc.param_log, rc.best_fit = [], [], np.inf


def keep_structure(here, part):
    """after the last stage, the structure for one data set and its record"""
    rc, mine = here[6], part[6]
    print("-------------------------------")
    print(f"Data set {mine.data_number}")
    mine.stages, mine.charge_sigma = rc.stages, rc.charge_sigma
    st.keep_result(mine)
    mine.misfit_final = mine.pattern_fom @ part[5].weight \
        if part[5].weight is not None else mine.pattern_fom.mean()
    name, folder = sim.output_names(part[0], mine)
    px.write_cif(os.path.join(folder, name + "_refined.cif"), part[0], part[1],
                 mine)


def run(here):
    """
    Everything for several sets of LACBED patterns, as felixrefine.py does it
    for one.  The checks in rc.checks are only for one.  Returns the data sets.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    start, parts = time.time(), separate(here)
    for h in parts:
        mine = h[6]
        print("-------------------------------")
        print(f"Data set {mine.data_number} of {len(parts)}: {mine.data_folder}, "
              f"beam direction {mine.incident_beam_direction.astype(int)}")
        if rc.refine_mode == 'S':
            mine.image_binning = 1
        sim.simulate(*h)
        if rc.refine_mode == 'S':
            sim.print_LACBED(*h[4:], 0)
            sim.save_LACBED(h[0], *h[4:])
            continue
        sim.load_experiment(*h[4:])
        st.compare_symmetry(h[0], mine)
        if rc.indexing_test:
            print("Other ways to index the patterns:")
            rc.indexing = (rc.indexing or []) + [
                {**row, "name": mine.set_name + row["name"]}
                for row in st.test_indexing(h)]
        sim.print_LACBED(*h[4:], 1)
    if rc.refine_mode == 'S':
        return parts
    scans = [np.copy(h[6].thickness) for h in parts]
    st.run_stages(here, lambda h: start_patterns(h, parts),
                  lambda h: sim.refine_together(h, parts))
    sim.save_structure(xtal, basis, rc)
    st.keep_result(rc)
    if rc.checks:
        st.warn(rc, "The checks are only for one data set and were not done")
    for h, scan in zip(parts, scans):
        keep_structure(here, h)
        sim.compare_thickness(h, scan)
        sim.final_simulation(h, scan)
        st.two_fold_test(h)
        sim.print_LACBED(*h[4:], 0)
        sim.print_LACBED(*h[4:], 2)
        sim.save_LACBED(h[0], *h[4:])
        figures.write_figures(h)
        if h[6].save_corrected:
            corrected.write_corrected(h)
    if rc.pdf_report:
        report.write_report(here, time.time() - start, parts)
    return parts
