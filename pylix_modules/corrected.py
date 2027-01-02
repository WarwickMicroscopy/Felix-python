# -*- coding: utf-8 -*-
"""
Measured patterns with the distortion taken out, for figures and for tests of
symmetry (save_corrected = 1 in felix.inp).

A refinement with correlation_type 4 finds one smooth distortion that is the
same for all patterns, and moves the simulation to match the experiment.  Here
the experiment is moved instead, by the opposite amount.  Single patterns are
never moved on their own, so a difference between patterns stays.

These patterns are for display.  They are not for another refinement: they have
been matched to one structure already.
"""
import copy
import os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from pylix_modules import figures
from pylix_modules import pylix as px
from pylix_modules import simulate as sim

LARGEST_ERROR = 0.5  # pixels, the distortion should be known better than this


def undistort(image, u):
    """
    The image without the displacement u (rows, columns) of each pixel, which
    is the one that sim.move(simulation, u) has.  Pixels that are exactly zero
    have no data, before and after.
    """
    n_y, n_x = image.shape
    grid = np.array(np.meshgrid(np.arange(n_y), np.arange(n_x), indexing='ij'),
                    dtype=float)
    # the simulation at p + u(p) is the experiment at p, so we need the p for
    # which p + u(p) is on the grid
    p = np.copy(grid)
    for _ in range(50):
        last, p = p, grid - np.array([map_coordinates(
            v, p, order=1, mode='nearest') for v in u])
        if np.abs(p - last).max() < 1e-4:
            break
    ok = image != 0
    if not ok.any():
        return np.zeros_like(image)
    # data near a gap must not be changed by the zeros in it
    nearest = distance_transform_edt(~ok, return_distances=False,
                                     return_indices=True)
    values = map_coordinates(image[tuple(nearest)], p, order=3, mode='nearest')
    use = map_coordinates(ok.astype(float), p, order=1, mode='constant') > 0.999
    tiny = 1e-6 * np.abs(image).max()
    return np.where(use, np.where(values == 0, tiny, values), 0.0)


def two_halves(here):
    """
    The distortion from each half of the patterns, on its own, as displacements
    of 000 in pixels [2, rows / columns, n, n].  None if there are too few.
    """
    bloch, cbed, rc = here[4:]
    used = np.flatnonzero(cbed.weight)
    if len(used) < 4:
        return None
    length = np.linalg.norm(bloch.g_pool[bloch.hkl_output][used], axis=1)
    used = used[np.argsort(length.round(4), kind='stable')]
    simulation = sim.processed_simulation(cbed, rc, rc.best_t)
    result = []
    for half in (used[::2], used[1::2]):
        part = copy.copy(cbed)
        part.weight = np.zeros_like(cbed.weight)
        part.weight[half] = cbed.weight[half] / cbed.weight[half].sum()
        part.distortion = np.copy(cbed.distortion)
        sim.fit_distortion(part, rc, simulation)
        result.append(sim.displacement(part, part.distortion, 0))
    return np.array(result)


def corrected_experiment(here):
    """
    Measured patterns without the distortion, [n, n, n_out].  After
    sim.final_simulation, which uses all pixels.
    """
    cbed = here[5]
    return np.stack([undistort(
        cbed.lacbed_expt_raw[:, :, j], sim.displacement(cbed, cbed.distortion, j))
        for j in range(cbed.lacbed_expt_raw.shape[2])], axis=2)


def save_stack(path, images):
    """images [n, n, n_out] as a .tif with one page for each, 32 bit"""
    pages = [Image.fromarray(np.ascontiguousarray(x, dtype=np.float32))
             for x in np.moveaxis(images, 2, 0)]
    pages[0].save(path, save_all=True, append_images=pages[1:])


def write_corrected(here):
    """
    Saves the corrected patterns, the measured ones in the same order, a
    description, and the figures.  Returns the folder, or None.
    """
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    if rc.correlation_type != 4 or cbed.distortion is None:
        print("save_corrected: no distortion was fitted (this needs "
              "correlation_type 4), so there are no corrected patterns")
        return None
    name, main = sim.output_names(xtal, rc)
    folder = os.path.join(main, "corrected")
    os.makedirs(folder, exist_ok=True)

    # how large is the distortion, and how well is it known?
    u = sim.displacement(cbed, cbed.distortion, 0)
    size, largest = np.sqrt((u**2).sum(axis=0).mean()), np.hypot(*u).max()
    halves = two_halves(here)
    lines = [f"Distortion of 000: {size:.2f} pixels (rms), at most {largest:.2f}"]
    warning = ""
    if halves is None:
        warning = "too few patterns to test the distortion"
    else:  # half of the difference is the error of the mean of two halves
        error = np.sqrt(((halves[0] - halves[1])**2).sum(axis=0).mean()) / 2
        lines.append("Uncertainty, from two halves of the patterns: "
                     f"{error:.2f} pixels (rms)")
        if error > LARGEST_ERROR or error > 0.5 * size > 0.05:
            warning = ("two halves of the patterns do not give the same "
                       "distortion, so the correction is not reliable")

    # the figure of merit with the corrected patterns: compared with the
    # simulation as it is, at the same pixels for before and after
    images = corrected_experiment(here)
    part, own = copy.copy(cbed), copy.copy(rc)
    part.lacbed_expt_raw, part.distortion = images, np.zeros_like(cbed.distortion)
    sim.prepare_experiment(part, own)
    part.valid &= cbed.valid
    part.weight = np.where(part.valid.any(axis=(0, 1)), cbed.weight, 0)
    sim.set_background(part, own)
    simulation = sim.processed_simulation(cbed, rc, rc.best_t)
    before = copy.copy(part)
    before.lacbed_expt = np.array(cbed.lacbed_expt)
    foms = [sim.mismatch(x, own, simulation) for x in (before, part)]
    merit = [100 * f @ part.weight / part.weight.sum() for f in foms]
    lines.append(f"Figure of merit without any distortion in the model: "
                 f"{merit[0]:.3f}% before the correction, {merit[1]:.3f}% after")
    if warning:
        lines.append(f"***{warning}***")
    print("Patterns corrected for distortion")
    print("\n".join("  " + x for x in lines))
    if warning:
        rc.warnings.append("save_corrected: " + warning)

    save_stack(os.path.join(folder, f"{name}_corrected.tif"), images)
    save_stack(os.path.join(folder, f"{name}_measured.tif"), cbed.lacbed_expt_raw)
    indices = bloch.hkl_indices[bloch.hkl_output]
    with open(os.path.join(folder, f"{name}_corrected.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join([
            f"{name}_corrected.tif: measured patterns without the distortion",
            f"{name}_measured.tif: the same patterns as they were measured", "",
            "One smooth distortion, the same for all patterns, was found by "
            "comparison with the",
            "refined simulation and taken out.  It can include a shift "
            "proportional to g, but no",
            "pattern was moved on its own.", "",
            *lines, "",
            f"Half width of the patterns: {rc.convergence_angle:.5f} 1/Angstrom",
            "0 = no data.  Intensities are interpolated, otherwise unchanged.",
            "Please say in a publication that the patterns were corrected in "
            "this way.  Don't refine",
            "with them: they have been matched to this structure already.", "",
            "page   h   k   l"] + [
            f"{j+1:4d}" + "".join(f"{int(x):4d}" for x in g)
            for j, g in enumerate(indices)]) + "\n")

    # the figures, with the corrected patterns and the simulation as it is
    part.lacbed_fit = simulation
    own.fom_array = np.array(rc.fom_array)
    own.fom_array[rc.best_t] = foms[1]
    part.weight = part.weight / part.weight.sum()
    figures.write_figures((xtal, basis, cell, hkl, bloch, part, own), folder,
                          " One smooth distortion, the same for all patterns, "
                          "was taken out of the experiment by comparison with "
                          "the refined simulation.")
    return folder
