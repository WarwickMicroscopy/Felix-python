# -*- coding: utf-8 -*-
"""
Continuous rotation electron diffraction, cRED (3D ED): the crystal turns with
a constant speed while patterns are recorded, so each frame is an integral over
a small range of angles, and a reflection is seen in several frames.

read_pets           orientation and frames, from PETS2 (.cif_pets)
read_profiles       rocking curves of the reflections, from PETS2 (.dat)
refine_orientation  small corrections, from the observed Bragg positions
choose_beams        the beams in each part of the rotation
simulate            Bloch wave calculation of all reflections in all frames
refine              variables, thickness etc. by least squares
                    on integrated intensities or on single frames, for one
                    data set or for several together
run                 everything, called by felixrefine.py

The Bloch wave calculation, structure factors, absorption, charges and the list
of variables are those used for LACBED patterns.

Coordinates: x is the rotation axis and the beam travels along -z, as in PETS.
A reflection g satisfies the Bragg condition when g_z = g^2/2K.  Vectors
include 2 pi, as everywhere in Felix.  Frames are counted from 0.
"""
import copy
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import jv
from pylix_modules import pylix as px
from pylix_modules import potential as pot
from pylix_modules import report
from pylix_modules import simulate as sim
from pylix_modules import strategy as st

BLOCK = 4  # frames that share a list of beams
TOGETHER = 16  # blocks in one calculation
LARGEST = 3.0  # 1/Angstrom, |g| of the beams if there is no g_limit
WEAK = 0.05  # 1/Angstrom, |s| of the beams included as a perturbation
SLOWEST = 0.15  # see crossing_speed, slower reflections are not refined
# directions that represent the angular width of the beam, half widths
TILTS = (0.0, 0.6, 1.5, 3.5, 9.0)
UNSTEADY = 0.05  # scatter of the angular steps, more is noise, see steady_angles
WIDEST = 0.5  # degrees, limit for the mosaic and bending in blur_matrix
# settings that can be a list with one value for each data set, see data_settings
FOR_EACH = ("cred_file", "cred_profiles", "cred_frames", "pixel_size",
            "beam_centre", "spot_radius", "cred_resolution", "initial_thickness",
            "final_thickness", "delta_thickness", "thickness_spread", "beam_spread")
WORKERS = max((os.cpu_count() or 2) // 2, 1)


@dataclass
class Rotation:
    """
    A cRED data set.  A 'reflection' is one crossing of the Ewald sphere, so
    the same indices can occur twice.  It is measured in several frames, and
    these measurements ('rows') are kept in one list, sorted by reflection.
    """
    orientation: np.ndarray  # orthogonal frame of the crystal to x, y, z
    angle: np.ndarray  # of the centre of each frame, radians
    step: float  # radians
    turn: np.ndarray  # corrections [n_frames, 2], rotations about x and y
    hkl: np.ndarray  # [n, 3]
    first: np.ndarray  # first row of each reflection [n + 1]
    frame: np.ndarray  # of each row
    counts: np.ndarray  # intensity of each row
    error: np.ndarray  # its standard deviation
    centre: np.ndarray  # observed Bragg position, frame number
    blocks: list | None = None  # see choose_beams
    table: np.ndarray | None = None
    simulated: np.ndarray | None = None  # integrated, on the scale of counts
    width: tuple | None = None  # see fit_curves
    tilts: np.ndarray = field(  # of the beam, see beam_tilts
        default_factory=lambda: np.zeros(1))
    left_out: list = field(default_factory=list)  # see select
    by_frame: bool = False  # fit every frame, not only integrated intensities
    # mosaic (1 or 6 numbers), bending, part, see blur_matrix
    blur: tuple = (0.01, 0.1, 0.3)
    path: np.ndarray | None = None  # g_x / g_y of each reflection
    axis: np.ndarray | None = None  # see tilt_axes
    blur_sigma: np.ndarray | None = None  # covariance of blur
    aligned: bool = False  # orientation from complete curves, see align
    pairs: tuple | None = None  # see frame_pairs

    @property
    def reflection(self):
        """the reflection of each row"""
        return np.repeat(np.arange(len(self.hkl)), np.diff(self.first))

    def total(self, values):
        """sum over the rows of each reflection"""
        return np.add.reduceat(values, self.first[:-1], axis=-1)

    def select(self, keep, reason=""):
        """
        Leaves out reflections.  With a reason their curves are kept in
        left_out: reason, indices, centre, frames, counts, errors.
        """
        if reason:
            for i in np.flatnonzero(~keep):
                k = slice(self.first[i], self.first[i+1])
                self.left_out.append((reason, self.hkl[i], self.centre[i],
                                      self.frame[k], self.counts[k],
                                      self.error[k]))
        rows = keep[self.reflection]
        self.first = np.append(0, np.cumsum(np.diff(self.first)[keep]))
        self.hkl, self.centre = self.hkl[keep], self.centre[keep]
        self.frame, self.counts, self.error = (
            x[rows] for x in (self.frame, self.counts, self.error))
        self.blocks = None


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------
def data_settings(rc):
    """
    Several data sets of the same material, to refine together: rc.cred_file is
    a list, and the other settings in FOR_EACH can be lists too.  Makes
    rc.data_sets, the settings of each data set, and leaves those of the first in
    rc.
    """
    if not isinstance(rc.cred_file, (list, tuple)):
        return
    n = len(rc.cred_file)
    if n == 0:
        raise ValueError("cred_file is an empty list")
    rc.data_sets = [{} for _ in range(n)]
    for name in FOR_EACH:
        value = getattr(rc, name)
        several = isinstance(value, (list, tuple))
        if name == "beam_centre":  # one of them is already a pair
            several = isinstance(value[0], (list, tuple))
        if several and len(value) != n:
            raise ValueError(f"{name} in felix.inp has {len(value)} values, but there "
                             f"are {n} data sets in cred_file")
        for k, settings in enumerate(rc.data_sets):
            settings[name] = value[k] if several else value
    rc.update_from_dict(rc.data_sets[0])
    if n == 1:
        rc.data_sets = None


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
        result.append((*(copy.deepcopy(x) for x in here[:6]), mine))
    return result


def set_name(rc):
    """to start a message with, if there are several data sets"""
    return f"Data set {rc.data_number}: " if rc.data_number else ""


def read_pets(path):
    """
    Reads a .cif_pets file.  Returns a dictionary with
    cell        a, b, c, alpha, beta, gamma, Angstroms and degrees
    ub          orientation matrix, 1/Angstrom, x along the rotation axis
    wavelength  Angstroms
    angle       of each virtual frame, degrees (alpha)
    beta        second tilt of each virtual frame, degrees.  The crystal is
                turned by beta about y, and then by alpha about x
    merged      number of frames in a virtual frame
    between     number of frames from one virtual frame to the next
    data        rows of h, k, l, intensity, sigma, number of virtual frame
    """
    with open(path, encoding='utf-8', errors='replace') as file:
        lines = [line.strip() for line in file]
    values = dict(line.split(None, 1) for line in lines
                  if line.startswith('_') and len(line.split()) > 1)

    def number(name):
        if name not in values:
            raise ValueError(f"{name} is missing in {path}")
        return float(re.sub(r"\(.*", "", values[name]))

    def table(name):
        """the columns of the loop that contains name"""
        i = next((k for k, line in enumerate(lines) if line == name), None)
        if i is None:
            raise ValueError(f"{name} is missing in {path}")
        while lines[i-1].startswith('_'):
            i -= 1
        names, rows = [], []
        while lines[i].startswith('_'):
            names.append(lines[i])
            i += 1
        while i < len(lines) and len(lines[i].split()) == len(names):
            rows.append(lines[i].split())
            i += 1
        return dict(zip(names, np.array(rows, dtype=float).T))

    def setting(text, default):
        """a number in the description of the measurement"""
        found = [line for line in lines if text in line]
        return int(float(found[0].split(':')[-1])) if found else default

    axes = table('_diffrn_zone_axis_alpha')
    alpha = axes['_diffrn_zone_axis_alpha']
    beta = axes.get('_diffrn_zone_axis_beta', np.zeros(len(alpha)))
    if np.ptp(beta) > 5:
        raise ValueError(f"beta changes by {np.ptp(beta):.1f} degrees in {path}, "
                         "only one rotation axis is possible")
    data = table('_refln_zone_axis_id')
    return dict(
        cell=[number(f'_cell_length_{x}') for x in 'abc']
        + [number(f'_cell_angle_{x}') for x in ('alpha', 'beta', 'gamma')],
        ub=np.array([[number(f'_diffrn_orient_matrix_UB_{i}{j}')
                      for j in (1, 2, 3)] for i in (1, 2, 3)]),
        wavelength=number('_diffrn_radiation_wavelength'),
        angle=alpha, beta=beta,
        merged=setting('number of merged frames', 1),
        between=setting('step between frames', 1),
        data=np.column_stack([data[f'_refln_{x}'] for x in (
            'index_h', 'index_k', 'index_l', 'intensity_meas',
            'intensity_sigma', 'zone_axis_id')]))


def read_profiles(path):
    """
    Reads the rocking curves written by PETS2 (reflprofiles_*.dat).  Columns
    have a fixed width, indices may touch each other.  Returns for each
    reflection its indices and an array with the columns frame (from 0),
    intensity and sigma.
    """
    curves, rows = [], None
    with open(path, encoding='utf-8', errors='replace') as file:
        for line in file:
            if '#' in line:
                rows = []
                curves.append(rows)
            elif line.strip() and rows is not None:
                rows.append([float(line[a:b]) for a, b in (
                    (0, 4), (4, 8), (8, 12), (96, 100), (54, 70), (70, 84))])
    curves = [np.array(rows) for rows in curves if rows]
    return [(c[0, :3].astype(int), c[:, 3:] - [1, 0, 0]) for c in curves]


def bragg_position(frame, counts):
    """
    Centroid of a rocking curve, only using the part around the maximum that is
    above a third of it and one frame on each side.  A curve can be only two
    frames wide, and without the extra frames its centre is too close to that
    of a frame.
    """
    top = int(np.argmax(counts))
    low = np.flatnonzero(counts < counts[top] / 3)
    a = max(low[low < top], default=-1) + 1
    b = min(low[low > top], default=len(counts))
    a, b = max(a - 1, 0), min(b + 1, len(counts))
    w = np.maximum(counts[a:b], 0)
    return float(w @ frame[a:b] / w.sum()) if w.sum() > 0 else float(frame[top])


def crystal_orientation(xtal, pets):
    """
    The rotation from the orthogonal frame of the crystal to that of the
    microscope at angle 0.  The unit cell in felix.cif is used, but it has to be
    the same as in PETS, with the same axes.
    """
    u = pets['ub'] @ np.linalg.inv(xtal.t_mat_cr2or / (2 * np.pi))
    left, stretch, right = np.linalg.svd(u)
    if np.abs(stretch - 1).max() > 0.03:
        raise ValueError("The unit cell in felix.cif does not agree with the "
                         "orientation matrix, which gives lengths "
                         + ", ".join(f"{x:.3f}" for x in np.linalg.norm(
                             np.linalg.inv(pets['ub']), axis=1))
                         + " Å. Both must use the same axes")
    if np.abs(stretch - 1).max() > 0.005:
        print(f"  ***The unit cells of felix.cif and PETS differ by "
              f"{100*np.abs(stretch-1).max():.1f}%***")
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        raise ValueError("The orientation matrix is for left-handed axes")
    return rotation


def load(xtal, bloch, rc):
    """
    Reads the data named in rc.cred_file and rc.cred_profiles.  With only the
    .cif_pets file each crossing is measured once, in the virtual frame that
    has the Bragg position closest to its centre.  If there are detector frames
    (rc.cred_frames) these intensities are only a start, see frames.py.
    """
    data = load_pets(xtal, bloch, rc)
    if rc.cred_frames:
        from pylix_modules import frames
        name, folder = sim.output_names(xtal, rc)
        frames.run(xtal, bloch, rc, data, rc.path,
                   os.path.join(folder, name + "_profiles.dat"))
    return data


def steady_angles(pets):
    """
    Angles alpha and beta of the virtual frames.  PETS can refine them for each
    frame, and then they have errors that are a large part of the step from one
    frame to the next.  In the simulation, an integral over the angles in each
    frame, this is much worse than a small smooth error, which is corrected later
    by refine_orientation.  So then a constant speed and beta are used.
    """
    alpha, beta = pets['angle'], pets['beta']
    n = np.arange(len(alpha))
    if len(n) < 3:
        return alpha, beta
    line = np.polyval(np.polyfit(n, alpha, 1), n)
    step = abs(line[1] - line[0])
    # the second difference is small for a speed that changes slowly
    noise = max(np.std(np.diff(x, 2)) for x in (alpha, beta)) / np.sqrt(6)
    if noise < UNSTEADY * step:
        return alpha, beta
    print(f"  The angles in the .cif_pets file have errors of {noise:.3f} degrees, "
          f"compared with a step of {step:.3f}. A constant speed is used instead")
    return line, np.full(len(n), beta.mean())


def load_pets(xtal, bloch, rc):
    """the data as they were integrated by PETS, see load"""
    def find(name):
        return name if os.path.isabs(name) else os.path.join(rc.path, name)

    pets = read_pets(find(rc.cred_file))
    wavelength = 2 * np.pi / bloch.big_k_mag
    if abs(wavelength / pets['wavelength'] - 1) > 0.01:
        raise ValueError(
            f"The wavelength is {pets['wavelength']} Å in {rc.cred_file}, but "
            f"{wavelength:.5f} Å for accelerating_voltage_kv = "
            f"{rc.accelerating_voltage_kv:g}")
    pets['angle'], pets['beta'] = steady_angles(pets)
    n_merged, between = pets['merged'], pets['between']
    step = (pets['angle'][-1] - pets['angle'][0]) \
        / (len(pets['angle']) - 1) / between
    # a virtual frame has the angle of its centre
    n_frames = (len(pets['angle']) - 1) * between + n_merged
    angle = np.radians(np.interp(
        np.arange(n_frames), np.arange(len(pets['angle'])) * between
        + (n_merged - 1) / 2, pets['angle'], left=np.nan, right=np.nan))
    ok = np.flatnonzero(np.isfinite(angle))
    step = np.radians(step)
    angle[:ok[0]] = angle[ok[0]] - step * np.arange(ok[0], 0, -1)
    angle[ok[-1]+1:] = angle[ok[-1]] + step * np.arange(1, n_frames - ok[-1])
    # a constant beta belongs to the orientation, small changes are corrections:
    # about the axis (0, cos alpha, sin alpha), and turns about z have no effect
    tilt = np.radians(pets['beta'].mean())
    orientation = np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [
        -np.sin(tilt), 0, np.cos(tilt)]]) @ crystal_orientation(xtal, pets)
    turn = np.zeros((n_frames, 2))
    turn[:, 1] = np.cos(angle) * (np.radians(np.interp(
        np.arange(n_frames), np.arange(len(pets['beta'])) * between
        + (n_merged - 1) / 2, pets['beta'])) - tilt)
    data = Rotation(orientation, angle, step, turn, *[None] * 6)
    print(f"cRED data: {n_frames} frames of {np.degrees(step):.4f} degrees, "
          f"from {np.degrees(angle[0]):.1f} to {np.degrees(angle[-1]):.1f}")

    if rc.cred_profiles:
        curves = read_profiles(find(rc.cred_profiles))
        curves = [c for c in curves if c[1][-1, 0] < n_frames and len(c[1]) > 4]
        set_rows(data, curves)
        data.centre = np.array([bragg_position(c[:, 0], c[:, 1])
                                for _, c in curves])
        return data
    # which virtual frame has the reflection in the middle?
    rows = pets['data']
    hkl, virtual = rows[:, :3].astype(int), rows[:, 5].astype(int) - 1
    middle = virtual * between + (n_merged - 1) / 2
    s, g = deviation(xtal, bloch, data, hkl, middle)
    away = -s / (g[:, 1] * step + 1e-9)  # frames from the middle to Bragg
    code = [tuple(h) + (round(x),) for h, x in
            zip(hkl.tolist(), (middle + away) / (3 * n_merged))]
    best = {}
    for i in np.argsort(np.abs(away))[::-1]:
        if abs(away[i]) < 0.35 * n_merged:
            best[code[i]] = i
    chosen = sorted(best.values())
    inside = np.arange(n_merged)
    set_rows(data, [(hkl[i], np.column_stack((
        virtual[i] * between + inside,
        np.full(n_merged, rows[i, 3] / n_merged),
        np.full(n_merged, rows[i, 4] / np.sqrt(n_merged))))) for i in chosen])
    data.centre = (middle + away)[chosen]
    return data


def set_rows(data, curves):
    """
    puts a list of (indices, columns frame, intensity, sigma) into data, each
    curve sorted by frame
    """
    data.hkl = np.array([h for h, _ in curves])
    data.first = np.append(0, np.cumsum([len(c) for _, c in curves]))
    rows = np.concatenate([c[np.argsort(c[:, 0])] for _, c in curves])
    data.frame = rows[:, 0].astype(int)
    data.counts, data.error = rows[:, 1], rows[:, 2]


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def rotations(data, frame, tilt=0.0):
    """
    Matrices from the orthogonal frame of the crystal to x, y, z for a list of
    positions in the rotation (frame numbers with a fraction), [n, 3, 3].
    tilt is an extra rotation about y, radians.
    """
    frame = np.asarray(frame, dtype=float)
    k = np.clip(np.floor(frame).astype(int), 0, len(data.angle) - 2)
    part = frame - k
    a = data.angle[k] * (1 - part) + data.angle[k+1] * part
    turn = data.turn[k] * (1 - part[:, None]) + data.turn[k+1] * part[:, None]
    turn = turn + [0.0, tilt]
    zero, one = np.zeros(len(a)), np.ones(len(a))
    rotation = np.array([[one, zero, zero], [zero, np.cos(a), -np.sin(a)],
                         [zero, np.sin(a), np.cos(a)]]).transpose(2, 0, 1)
    # the correction is a rotation by a small angle about an axis in the plane
    # x, y (Rodrigues)
    size = np.linalg.norm(turn, axis=1) + 1e-30
    x, y = turn.T / size
    cross = np.array([[zero, zero, y], [zero, zero, -x], [-y, x, zero]]
                     ).transpose(2, 0, 1)
    small = np.eye(3) + np.sin(size)[:, None, None] * cross \
        + (1 - np.cos(size))[:, None, None] * cross @ cross
    return small @ rotation @ data.orientation


def deviation(xtal, bloch, data, hkl, frame):
    """
    Deviation parameters of reflections hkl [n, 3], each at its own position
    frame [n], and their g-vectors
    """
    g = np.einsum('nij,nj->ni', rotations(data, frame),
                  hkl @ xtal.t_mat_cr2or.T)
    return g[:, 2] - np.sum(g**2, axis=1) / (2 * bloch.big_k_mag), g


def bragg_error(xtal, bloch, data):
    """
    Observed Bragg positions: the angles by which the crystal would have to turn
    to make the calculated ones agree, degrees, and the differences in frames
    """
    s, g = deviation(xtal, bloch, data, data.hkl, data.centre)
    return np.degrees(s / np.linalg.norm(g[:, :2], axis=1)), \
        -s / (np.where(g[:, 1] < 0, -1, 1) * np.maximum(np.abs(g[:, 1]), 1e-6)
              * data.step)


def robust_fit(columns, target, weight, prior):
    """
    Least squares for target = change @ columns, where differences much larger
    than the others count less (wrong indices, overlaps).  prior is the inverse
    variance expected for each parameter.
    """
    w = weight
    for _ in range(5):
        change = np.linalg.solve((columns * w) @ columns.T + np.diag(prior),
                                 (columns * w) @ target)
        x = np.abs(target - change @ columns) * np.sqrt(weight)
        typical = 1.483 * np.median(x) + 1e-9
        w = weight / (1 + (x / (3 * typical))**2)
    return change


def refine_orientation(xtal, bloch, data, window=25, use=None):
    """
    Corrects the orientation, data.turn, by least squares on the difference
    between the observed Bragg positions and the calculated ones.

    A small rotation t of the crystal changes the deviation parameter by
    t_x g_y - t_y g_x (a rotation about the beam changes nothing).  First t_x
    and t_y are what results from a rotation of the crystal on its holder (three
    angles), a rotation axis that is not at right angles to the beam, and an
    error of the angular step.

    The speed of a stage is not constant and its axis wobbles.  So then t is
    found for each frame from the reflections in a rolling window, +/- window
    frames, or more if there are fewer than 12.  Inside the window t is linear,
    and reflections count less towards its edges.  window = 0: leave this out.

    use : which reflections, None = all
    """
    n = len(data.angle)
    use = np.arange(len(data.hkl)) if use is None else use
    hkl, centre = data.hkl[use], data.centre[use]

    def equations():
        s, g = deviation(xtal, bloch, data, hkl, centre)
        # the error of a position is part of a frame, and a small angle
        size = np.linalg.norm(g[:, :2], axis=1)
        weight = 1 / ((0.3 * data.step * g[:, 1])**2
                      + (np.radians(0.01) * size)**2)
        return -s, weight, np.array([g[:, 1], -g[:, 0]])

    a = data.angle
    one, zero = np.ones(n), np.zeros(n)
    terms = np.array([(one, zero), (zero, one), (zero, np.cos(a)),
                      (zero, np.sin(a)), ((a - a.mean()) / np.ptp(a), zero)])
    k = np.clip(np.round(centre).astype(int), 0, n - 1)
    for _ in range(4):
        target, weight, effect = equations()
        change = robust_fit(np.sum(terms[:, :, k] * effect, axis=1), target,
                            weight, np.full(5, 1 / np.radians(5)**2))
        data.turn = data.turn + np.tensordot(change, terms, 1).T
    if not window or len(use) < 12:
        return
    at = np.append(np.arange(0, n - 1, max(window / 5, 1)), n - 1)
    # no extrapolation beyond the first and last reflections
    edge = np.sort(centre)[[2, -3]]
    middle = np.clip(at, *edge)
    for _ in range(3):
        target, weight, effect = equations()
        found = np.zeros((len(at), 2))
        for i, f in enumerate(middle):
            away = np.abs(centre - f)
            width = max(window, np.sort(away)[11] * 1.1)
            near = away < width
            x = (centre[near] - f) / width
            columns = np.concatenate((effect[:, near], effect[:, near] * x))
            found[i] = robust_fit(
                columns, target[near], weight[near] * (1 - np.abs(x)**3)**3,
                np.full(4, 1 / np.radians(0.2)**2))[:2]
        data.turn = data.turn + np.column_stack([
            np.interp(np.arange(n), at, f) for f in found.T])


def check_orientation(xtal, bloch, data, window, parts=5):
    """
    The error for reflections that were not used: each fifth of them is left
    out in turn.  Returns the angles in degrees.
    """
    start, error = np.copy(data.turn), np.zeros(len(data.hkl))
    part = np.random.default_rng(0).permutation(len(error)) % parts
    for i in range(parts):
        data.turn = start
        refine_orientation(xtal, bloch, data, window, np.flatnonzero(part != i))
        error[part == i] = bragg_error(xtal, bloch, data)[0][part == i]
    data.turn = start
    return error


def find_orientation(xtal, bloch, data, window):
    """refine_orientation, and prints how good it is"""
    def text(error):
        size = np.abs(error)
        return f"{np.median(size):.4f} degrees, 90% below " \
            f"{np.percentile(size, 90):.4f}"

    print("Orientation from the Bragg positions of "
          f"{len(data.hkl)} reflections")
    print(f"  Error at the start (median)      "
          f"{text(bragg_error(xtal, bloch, data)[0])}")
    start = np.copy(data.turn)
    refine_orientation(xtal, bloch, data, 0)
    print(f"  one correction for all frames    "
          f"{text(bragg_error(xtal, bloch, data)[0])}")
    if window and len(data.hkl) >= 12:
        data.turn = np.copy(start)
        print(f"  rolling window, +/-{window:3g} frames    "
              + text(check_orientation(xtal, bloch, data, window))
              + ", for reflections left out")
        refine_orientation(xtal, bloch, data, window)
    x, y = np.degrees(np.ptp(data.turn, axis=0))
    print(f"  The correction changes by {x:.3f} degrees about the rotation axis "
          f"and {y:.3f} at right angles to it")


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
def structure_table(here, hkl, atoms=None):
    """
    U_g / K for a list of indices, the elastic and absorptive part.  With atoms,
    a list of numbers in the basis, the part of these atoms.
    """
    xtal, basis, cell, _, bloch, _, rc = here
    parts = np.array_split(hkl, WORKERS if len(hkl) > 5000 else 1)
    with ThreadPoolExecutor(WORKERS) as pool:
        total, absorbed = (np.concatenate(x) for x in zip(*pool.map(
            lambda part: px.structure_factors(xtal, basis, cell, rc, part,
                                              bloch.electron_velocity, atoms),
            parts)))
    if xtal.structure_factors:
        pot.apply_groups(xtal.structure_factors, hkl, total,
                         xtal.cell_volume / pot.VOLTS)
    if rc.absorption_method == 1:
        absorbed = 0.01 * rc.absorption_per * total
    return (total + 1j * absorbed) * bloch.relativistic_correction \
        / (np.pi * xtal.cell_volume) * 2 * np.pi**2 / bloch.big_k_mag


@dataclass
class Block:
    """a few frames that share a list of beams"""
    frames: np.ndarray
    strong: np.ndarray  # indices [n_strong, 3], 000 is the first
    weak: np.ndarray
    rows: np.ndarray  # measurements in these frames
    beam: np.ndarray  # the beam of each one, a number in strong
    # places in the table of structure factors
    inside: np.ndarray | None = None
    inwards: np.ndarray | None = None  # weak to strong
    outwards: np.ndarray | None = None


def index_code(hkl):
    """one number for each triple of indices"""
    hkl = np.asarray(hkl, dtype=np.int64)
    return ((hkl[..., 0] << 20) + hkl[..., 1] << 20) + hkl[..., 2]


def index_table(lists):
    """
    The different indices in a list of arrays [..., 3], in order, and a function
    that gives the places of indices in this table
    """
    lists = [x for x in lists if x.size]
    low = np.min([x.reshape(-1, 3).min(axis=0) for x in lists], axis=0)
    high = np.max([x.reshape(-1, 3).max(axis=0) for x in lists], axis=0)
    found = np.zeros(high - low + 1, dtype=bool)
    for x in lists:
        found[tuple(np.moveaxis(x - low, -1, 0))] = True
    place = np.zeros(found.shape, dtype=np.int32)
    place[found] = np.arange(np.count_nonzero(found))
    return np.argwhere(found) + low, \
        lambda x: place[tuple(np.moveaxis(x - low, -1, 0))]


def choose_beams(here, data, number, wider=1.0, reach=0.0):
    """
    The beams for each few frames of the rotation, data.blocks, chosen once.

    Always included are the reflections measured in these frames.  The others
    are those that are close to the Bragg condition and couple strongly to the
    incident beam or to the measured reflections, as in sim.choose_beams.  The
    limit for this is the same in all blocks, so a block has more beams if more
    of them matter.  It takes as much time as with number beams in each.
    Beams further away are weak and included as a perturbation, up to a
    deviation parameter WEAK * wider.  The beam has a range of directions, and
    these have to be the right beams up to a tilt of reach (radians).
    """
    xtal, _, _, _, bloch, _, rc = here
    limit = rc.g_limit if rc.g_limit > 1e-9 else 2 * np.pi * LARGEST
    size = [int(limit * np.linalg.norm(v) / (2 * np.pi)) for v in
            xtal.t_mat_c2o.T]
    pool = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in size],
                                indexing='ij'), axis=-1).reshape(-1, 3)
    # those that the centring of the lattice allows
    pure = np.all(np.abs(xtal.symmetry_matrix - np.eye(3)) < 1e-6, axis=(1, 2))
    phase = pool @ xtal.symmetry_vector[pure].T
    pool = pool[np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1)]
    g_o = pool @ xtal.t_mat_cr2or.T
    g_mag = np.linalg.norm(g_o, axis=1)
    pool, g_o, g_mag = (x[(g_mag < limit) & (g_mag > 0)]
                        for x in (pool, g_o, g_mag))

    order = np.argsort(data.frame, kind='stable')
    in_order, reflection = data.frame[order], data.reflection
    data.blocks, distance, nearby = [], [], []
    for start in range(0, len(data.angle), BLOCK):
        frames = np.arange(start, min(start + BLOCK, len(data.angle)))
        rows = order[np.searchsorted(in_order, start):
                     np.searchsorted(in_order, frames[-1] + 1)]
        if len(rows) == 0:
            continue
        ends = np.array([frames[0] - 0.5, frames.mean(), frames[-1] + 0.5])
        g_z = np.concatenate([g_o @ rotations(data, ends, x)[:, 2].T for x in
                              ((-reach, 0.0, reach) if reach else (0.0,))],
                             axis=1)
        s = g_z - g_mag[:, None]**2 / (2 * bloch.big_k_mag)
        s = np.where(s.min(axis=1) * s.max(axis=1) < 0, 0,
                     np.abs(s).min(axis=1))
        near = np.flatnonzero(s < 2 * np.pi * WEAK * wider)
        measured, beam = np.unique(data.hkl[reflection[rows]], axis=0,
                                   return_inverse=True)
        distance.append(s[near])
        nearby.append(pool[near])
        data.blocks.append(Block(frames, measured, None, rows,
                                 beam.ravel() + 1))
    zero = np.zeros((1, 3), dtype=int)
    hkl, place = index_table([near[:, None] - np.concatenate((zero, b.strong))
                              for near, b in zip(nearby, data.blocks)])
    potential = np.abs(structure_table(here, hkl))
    scores = []
    for k, (b, near, s) in enumerate(zip(data.blocks, nearby, distance)):
        others = ~np.isin(index_code(near), index_code(b.strong))
        nearby[k], distance[k] = near, s = near[others], s[others]
        u = potential[place(near[:, None] - np.concatenate((zero, b.strong)))]
        scores.append((u[:, 0] + u[:, 1:].mean(axis=1)) / np.maximum(s, 5e-3))

    # the time is proportional to the square of the number of beams
    least = np.array([len(b.strong) + 1 for b in data.blocks])
    limits = np.append(np.unique(np.concatenate(scores)), np.inf)
    ranked = [np.sort(x) for x in scores]
    low, high = 0, len(limits) - 1  # high: only measured reflections
    while low < high:
        middle = (low + high) // 2
        n = least + [len(x) - np.searchsorted(x, limits[middle]) for x in ranked]
        low, high = (middle + 1, high) if np.mean(n.astype(float)**2) \
            > number**2 else (low, middle)
    for b, near, s, score in zip(data.blocks, nearby, distance, scores):
        # beams with nearly the same importance stay together
        chosen = score >= limits[low] * (1 - 1e-6)
        b.strong = np.concatenate((zero, b.strong, near[chosen]))
        b.weak = near[~chosen & (s > 0.01)]
    make_table(data)
    bloch.n_beams = int(np.mean([len(b.strong) for b in data.blocks]))


def make_table(data):
    """
    data.table, the indices of all structure factors that are needed, and the
    places of those for each block
    """
    pairs = [(b.strong[:, None] - b.strong, b.strong[:, None] - b.weak,
              b.weak[:, None] - b.strong) for b in data.blocks]
    data.table, place = index_table([x for p in pairs for x in p if x.size])
    for b, p in zip(data.blocks, pairs):
        b.inside, b.inwards, b.outwards = (place(x) for x in p)


def propagate(potential, s_g, m, scale, thickness, out):
    """
    The same calculation as sim.propagate, for several blocks at once: a cRED
    data set has hundreds of them with few orientations each, and products of
    stacks of matrices are much faster than one after the other.

    potential : complex (n_blocks, n_beams, n_beams)
    s_g : (n_blocks, n_orientations, n_beams)
    m : (n_blocks, n_beams) correction for the inclination of the surface
    scale : (n_blocks,) multiplies the thickness
    thickness : (n_thickness,), Angstroms
    out : (n_blocks, n_out) output beams of each block
    returns intensities (n_thickness, n_blocks, n_orientations, n_out)
    """
    scale = scale[:, None, None]
    v = potential * m[:, :, None] * m[:, None, :] * scale
    diagonal = s_g * m[:, None]**2 * scale
    lo, hi = diagonal.min(axis=(1, 2)), diagonal.max(axis=(1, 2))
    centre = (lo + hi) / 2
    radius = (hi - lo) / 2 + np.linalg.norm(v, 2, axis=(1, 2))
    r = radius[:, None, None]
    v_t = (v.transpose(0, 2, 1) / r).astype(np.complex64)
    d = ((diagonal - centre[:, None, None]) / r).astype(np.float32)

    # slices as in sim.propagate, absorption must not let the terms grow
    growth = np.linalg.norm(v - v.conj().transpose(0, 2, 1), 2, axis=(1, 2)) / 2
    slice_ = min(sim.SLICE, 2 / max(growth.max(), 1e-9))
    number = np.maximum(np.ceil(thickness / slice_ - 1e-9), 1).astype(int) - 1
    psi = np.zeros(d.shape, np.complex64)
    psi[:, :, 0] = (1 / m[:, 0])[:, None]
    result = np.empty((len(thickness), *s_g.shape[:2], out.shape[1]), np.float32)
    blocks = np.arange(len(out))[:, None]
    for n in range(number.max() + 1):
        ends = np.flatnonzero(number == n)
        inside = thickness[ends] - n * slice_
        if n < number.max():  # and the wave at the end of the slice
            inside = np.append(inside, slice_)
        x = np.multiply.outer(radius, inside)  # [blocks, t]
        k = np.arange(int(x.max() + 6 * x.max()**(1/3) + 12))
        series = ((2 - (k == 0)) * 1j**(k % 4) * jv(k, x[..., None])
                  * np.exp(1j * centre[:, None] * inside)[..., None]
                  ).astype(np.complex64)  # [blocks, t, k]
        phi = np.empty((len(k), len(out), out.shape[1], d.shape[1]),
                       np.complex64) if len(ends) else None
        onward, new = 0, psi
        for j in k:
            if j == 1:
                psi, new = new, new @ v_t + d * new
            elif j > 1:
                psi, new = new, 2 * (new @ v_t + d * new) - psi
            if phi is not None:
                phi[j] = new[blocks, :, out]
            if n < number.max():
                onward = onward + series[:, -1, j][:, None, None] * new
        if phi is not None:
            wave = (series[:, :len(ends)] @ phi.transpose(1, 0, 2, 3).reshape(
                len(out), len(k), -1)).reshape(
                    len(out), len(ends), out.shape[1], d.shape[1])
            wave = wave * m[blocks, out][:, None, :, None]
            result[ends] = (wave.real**2 + wave.imag**2).transpose(1, 0, 3, 2)
        psi = onward
    return result


def prepare_block(here, data, b, sampling, thickest):
    """
    For a block: the number of angles in each frame (see simulate), the slope of
    the surface, the correction m for its inclination, and the vectors g
    """
    xtal, _, _, _, bloch, _, rc = here
    normal = xtal.t_mat_c2o @ rc.normal
    normal = normal / np.linalg.norm(normal)
    middle = rotations(data, [b.frames.mean()])[0]
    slope = 1 / abs(middle[2] @ normal) if rc.plate else 1.0
    if slope > 6:
        raise ValueError(
            "plate = 1, but the surface with the direction normal = "
            f"{rc.normal.tolist()} is seen edge-on in frame "
            f"{b.frames[0]+1}. Is this the right direction?")
    g_o = b.strong @ xtal.t_mat_cr2or.T
    g_y = np.abs(g_o[np.unique(b.beam)] @ middle[1]).max()
    n = int(np.ceil(sampling * g_y * data.step * thickest * slope
                    / (2 * np.pi)))
    m = np.ones(len(g_o)) if not rc.plate else 1 / np.sqrt(
        1 - (g_o @ (normal / (middle[2] @ normal))) / bloch.big_k_mag)
    return max(n, 1), slope, m, g_o


def block_matrix(here, data, b, u, g_o, n, angles):
    """
    For a block with n directions in each frame: the matrix of the potential,
    with the weak beams as a perturbation, and the deviation parameters
    [n_tilts, n_frames * n, n_beams]
    """
    xtal, big_k = here[0], here[4].big_k_mag
    inside = (np.arange(n) + 0.5) / n - 0.5
    position = np.add.outer(b.frames, inside).ravel()
    up = np.array([rotations(data, position, x)[:, 2] for x in angles])
    s = up @ g_o.T - np.sum(g_o**2, axis=1) / (2 * big_k)
    s[..., 0] = 0
    weak = b.weak @ xtal.t_mat_cr2or.T
    s_weak = weak @ up.mean(axis=(0, 1)) - np.sum(weak**2, axis=1) / (2 * big_k)
    part = u[b.inside] - (u[b.inwards] / s_weak) @ u[b.outwards]
    # U_0 is already in K, but its absorption is not
    np.fill_diagonal(part, 1j * np.diag(part).imag)
    return part, s


def simulate(here, data, thickness, sampling=1.0, tilts=None):
    """
    Intensity of each measurement (row) for a list of thicknesses,
    [n_thickness, n_rows], relative to the incident beam and averaged over the
    range of angles in a frame.

    A rocking curve has no detail finer than 1/thickness, so an integral needs
    no more than one point for each change 1/thickness of the deviation
    parameter.  sampling multiplies the number of points: use 2 or more if the
    intensity of each single frame matters, not only their sum.

    With a list of tilts (radians, about y) the result is [n_tilts, n_thickness,
    n_rows], see beam_tilts.

    With rc.plate = 1 the crystal is a plate with the surface normal rc.normal,
    and its thickness along the beam changes during the rotation.  Otherwise
    the thickness is the same in all frames.
    """
    xtal, basis, cell, _, bloch, _, rc = here
    sim.prepare_crystal(xtal, basis, cell, bloch, rc)
    if data.blocks is None:
        choose_beams(here, data, rc.min_strong_beams, 1.0,
                     0.0 if tilts is None else np.abs(tilts).max())
    u = structure_table(here, data.table)
    angles = np.zeros(1) if tilts is None else np.asarray(tilts, dtype=float)
    n_a = len(angles)
    thickness = np.atleast_1d(np.asarray(thickness, dtype=float))
    result = np.zeros((n_a, len(thickness), len(data.frame)), np.float32)

    def calculate(group):
        """several blocks, with the largest number of beams and angles"""
        blocks = [data.blocks[i] for i in group]
        n = max(prepared[i][0] for i in group)
        n_beams = max(len(b.strong) for b in blocks)
        outs = [np.unique(b.beam) for b in blocks]
        out = np.zeros((len(group), max(map(len, outs))), dtype=int)
        potential = np.zeros((len(group), n_beams, n_beams), complex)
        s = np.zeros((len(group), n_a, BLOCK * n, n_beams))
        m = np.ones((len(group), n_beams))
        slope = np.array([prepared[i][1] for i in group])
        for i, b in enumerate(blocks):
            _, _, m_b, g_o = prepared[group[i]]
            size, n_angles = len(g_o), len(b.frames) * n
            potential[i, :size, :size], s[i, :, :n_angles, :size] = \
                block_matrix(here, data, b, u, g_o, n, angles)
            out[i, :len(outs[i])] = outs[i]
            m[i, :size] = m_b
        values = propagate(potential, s.reshape(len(group), -1, n_beams), m,
                           slope, thickness, out).reshape(
            len(thickness), len(group), n_a, BLOCK, n, -1).mean(axis=4)
        for i, b in enumerate(blocks):
            for a in range(n_a):
                result[a][:, b.rows] = values[
                    :, i, a, data.frame[b.rows] - b.frames[0],
                    np.searchsorted(outs[i], b.beam)]

    prepared = [prepare_block(here, data, b, sampling, thickness.max())
                for b in data.blocks]
    # blocks of nearly the same size together
    order = sorted(range(len(prepared)), key=lambda i: (
        prepared[i][0] * len(data.blocks[i].strong)**2))
    groups = [order[i:i+TOGETHER] for i in range(0, len(order), TOGETHER)]
    with sim.threadpool_limits(1, "blas"), ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(calculate, groups[::-1]))
    rc.iter_count += 1
    return result[0] if tilts is None else result


# ---------------------------------------------------------------------------
# derivatives
# ---------------------------------------------------------------------------
GEOMETRY = (30, 31, 32, 33, 34, 35, 41)  # variables that move the reflections
DIRECT = 4  # with fewer variables finite differences are faster


def table_slopes(here, data, values):
    """
    Derivatives of the structure factors in data.table for all variables,
    [n_variables, n].  Only the atoms that a variable changes are calculated.
    """
    xtal, basis, cell, _, bloch, _, rc = here

    def move(x):
        rc.refined_variable = np.array(x, dtype=float)
        sim.update_variables(xtal, basis, rc)
        sim.prepare_crystal(xtal, basis, cell, bloch, rc)
        return np.column_stack((
            basis.atom_position, basis.u_aniso.reshape(basis.n_atoms, -1),
            basis.occupancy, basis.kappa, basis.pv))

    result = np.zeros((len(values), len(data.table)), np.complex64)
    for i, typ in enumerate(rc.refined_variable_type):
        if typ in GEOMETRY or not rc.applies(i):
            continue
        d = np.zeros(len(values))
        d[i] = 0.01 * rc.refined_variable_scale[i]
        ends = [sim.within_limits(basis, rc, values + x) for x in (d, -d)]
        step = ends[0][i] - ends[1][i]
        if step == 0:
            continue
        atoms = None
        if not xtal.structure_factors:
            atoms = np.flatnonzero(np.any(np.abs(
                move(ends[0]) - move(ends[1])) > 1e-6 * abs(step), axis=1))
        for x, sign in zip(ends, (1, -1)):
            move(x)
            result[i] += sign / step * structure_table(here, data.table, atoms)
    move(values)
    return result


def derivatives(here, data, values, thickness, weight, sampling=1.0, tilts=None):
    """
    Derivatives of the intensities in simulate for all variables, [n_variables,
    n_rows], summed over thicknesses and tilts with weight [n_tilts,
    n_thickness].

    The wave is exp(iAt) psi_0 and with the eigenvectors C and eigenvalues e of
    A its derivative is known exactly,

        C [(C^-1 dA C) * F] C^-1 psi_0,
        F_jk = (exp(i e_j t) - exp(i e_k t)) / (e_j - e_k)

    (see e.g. Najfeld & Havel, Adv. Appl. Math. 16, 321 (1995)).  So the
    eigenvectors are needed once for each direction, and two products of
    matrices for each variable, instead of a complete simulation.  The change
    of the small correction for weak beams is not included.
    """
    slopes_u = table_slopes(here, data, values)
    useful = np.any(slopes_u, axis=1)
    slopes_u = slopes_u[useful]
    if len(slopes_u) == 0:
        return np.zeros((len(values), len(data.frame)), np.float32)
    u = structure_table(here, data.table)
    angles = np.zeros(1) if tilts is None else np.asarray(tilts, dtype=float)
    thickness = np.atleast_1d(np.asarray(thickness, dtype=float))
    result = np.zeros((len(slopes_u), len(data.frame)), np.float32)

    def calculate(b):
        n, slope, m, g_o = prepare_block(here, data, b, sampling, thickness.max())
        part, s = block_matrix(here, data, b, u, g_o, n, angles)
        both = np.outer(m, m) * slope
        size, part = len(m), part * both
        change = slopes_u[:, b.inside]
        middle = np.arange(size)
        change[:, middle, middle] = 1j * change[:, middle, middle].imag
        change = (change * both.astype(np.float32)).reshape(-1, size)
        for f, frame in enumerate(b.frames):
            rows = b.rows[data.frame[b.rows] == frame]
            if len(rows) == 0:
                continue
            out = b.beam[data.frame[b.rows] == frame]
            for k_a in range(len(angles)):
                for diagonal in s[k_a, f*n:(f+1)*n]:
                    e_, c_ = np.linalg.eig(part + np.diag(diagonal * m**2 * slope))
                    back = np.linalg.inv(c_)
                    start = back[:, 0] / m[0]
                    leave = (c_[out] * m[out, None])
                    inner = (back.astype(np.complex64) @ (
                        change @ c_.astype(np.complex64)).reshape(-1, size, size)
                             ).reshape(len(change) // size, -1)
                    for k_t, t in enumerate(thickness):
                        x = (e_[:, None] - e_) * t / 2
                        x = np.where(np.abs(x) < 1e-5, 1e-5, x)
                        factor = 1j * t * np.sin(x) / x * np.exp(
                            0.5j * t * (e_[:, None] + e_)) * start
                        wave = leave @ (np.exp(1j * e_ * t) * start)
                        # sum over k, then j
                        turn = (np.conj(wave)[:, None] * leave)
                        moved = np.einsum('vjk,jk->vj', inner.reshape(
                            -1, size, size), factor.astype(np.complex64))
                        result[:, rows] += weight[k_a, k_t] * 2 / n * (
                            moved @ turn.T.astype(np.complex64)).real

    with sim.threadpool_limits(1, "blas"), ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(calculate, data.blocks))
    everything = np.zeros((len(values), len(data.frame)), np.float32)
    everything[useful] = result
    return everything


# ---------------------------------------------------------------------------
# comparison with experiment and refinement
# ---------------------------------------------------------------------------
class Comparison:
    """
    Measured intensities, summed over the frames of each reflection, their
    weights and the scale of the simulation.

    An intensity has the error given by PETS and one that is proportional to it
    (rc.cred_error).  The scale is linear between rc.scale_points points during
    the rotation, since the illuminated volume can change.
    """

    def __init__(self, data, rc):
        self.measured = data.total(data.counts)
        self.error = np.sqrt(data.total(data.error**2))
        self.weight = 1 / (self.error**2 + (rc.cred_error * self.measured)**2)
        self.norm = self.weight @ self.measured**2
        n = max(int(rc.scale_points), 1)
        at = np.linspace(0, len(data.angle) - 1, n)
        self.hats = np.ones((1, len(self.measured))) if n == 1 else np.array(
            [np.interp(data.centre, at, row) for row in np.eye(n)])

    def scale(self, simulated):
        """the best scale, for each reflection"""
        root = np.sqrt(self.weight)
        return np.linalg.lstsq((self.hats * simulated * root).T,
                               self.measured * root, rcond=None)[0] @ self.hats

    def misfit(self, simulated):
        """
        The part of each reflection in the figure of merit, times their number.
        The figure of merit is the weighted sum of squares, wR^2.
        """
        difference = self.measured - self.scale(simulated) * simulated
        return self.weight * difference**2 * len(difference) / self.norm

    def r_factors(self, simulated):
        """R for amplitudes, and wR for intensities"""
        f = np.sqrt(np.maximum(self.measured, 0))
        f_c = np.sqrt(np.maximum(self.scale(simulated) * simulated, 0))
        return np.abs(f - f_c).sum() / f.sum(), \
            np.sqrt(self.misfit(simulated).mean())

    def equations(self, simulated, derivatives):
        """
        Least-squares matrix, and vector for each reflection [n, n_parameters].
        The scale follows the other parameters.
        """
        root, scale = np.sqrt(self.weight / self.norm), self.scale(simulated)
        columns = derivatives * scale * root
        base = np.linalg.qr((self.hats * simulated * root).T)[0]
        columns = columns - (columns @ base) @ base.T
        residual = (self.measured - scale * simulated) * root
        return columns @ columns.T, (columns * residual).T


def slopes(data, curves):
    """derivative of curves (rows, sorted by frame) for the frame number"""
    last = data.first[1:] - 1
    after, before = np.arange(1, len(curves) + 1), np.arange(-1, len(curves) - 1)
    after[last], before[data.first[:-1]] = last, data.first[:-1]
    return (curves[after] - curves[before]) / np.maximum(
        data.frame[after] - data.frame[before], 1)


class FrameComparison(Comparison):
    """
    The same for every single frame (rc.fit_frames = 1).

    Errors of the frames of one curve are not independent.  A curve has
    rc.cred_error       a relative error of its intensity, all frames together
    rc.position_error   an error of its position, degrees of rotation
    rc.frame_error      an independent error of each frame, a fraction of the
                        maximum, and the error given by PETS
    so a curve in many frames has not more weight than one in few.  The first
    two change a curve along itself and along its slope.  The simulated curve
    has to be used for this: with the measured one a wrong shape can be
    explained by a large error of the intensity, and the scale is much too low.

    loose : a larger error of positions (degrees) and intensities, so that only
        the shape of the curves matters
    """

    def __init__(self, data, rc, loose=0.0):
        super().__init__(data, rc)
        self.data, self.summed = data, self.measured
        self.measured = data.counts
        self.position = np.radians(max(rc.position_error, loose)) / abs(data.step)
        self.relative = 0.5 if loose else rc.cred_error
        top = np.maximum.reduceat(data.counts, data.first[:-1])
        self.sigma = np.sqrt(data.error**2 + (
            rc.frame_error * top[data.reflection])**2)
        self.row_hats = self.hats[:, data.reflection]

    def whitening(self, simulated):
        """
        A function that changes values of rows [..., n] into others that have
        independent errors of 1: the inverse root of the covariance matrix
        1 + A A^T for each reflection, where A has two columns
        """
        data, r = self.data, self.data.reflection
        size = self.summed / np.maximum(data.total(simulated), 1e-30)
        columns = np.array([self.relative * simulated,
                            self.position * slopes(data, simulated)]) \
            * size[r] / self.sigma
        square = data.total(columns[:, None] * columns).transpose(2, 0, 1)
        value, vector = np.linalg.eigh(square)
        value = np.maximum(value, 1e-12)
        # (1 - 1/sqrt(1+x)) / x
        root = np.sqrt(1 + value)
        middle = (vector / (root * (1 + root))[:, None]) \
            @ vector.transpose(0, 2, 1)

        def whiten(x):
            y = x / self.sigma
            part = data.total(columns * y[..., None, :])  # [..., 2, n]
            part = np.einsum('nij,...jn->...in', middle, part)
            return y - np.sum(columns * part[..., r], axis=-2)
        return whiten

    def fitted(self, simulated):
        """the best scale for each row, whitening, differences"""
        whiten = self.whitening(simulated)
        target = whiten(self.measured)
        scale = np.linalg.lstsq(whiten(self.row_hats * simulated).T, target,
                                rcond=None)[0] @ self.row_hats
        return scale, whiten, target - whiten(scale * simulated)

    def scale(self, simulated):
        """the best scale, for each row"""
        return self.fitted(simulated)[0]

    def misfit(self, simulated):
        """as for integrated intensities, one value for each reflection"""
        return self.data.total(self.fitted(simulated)[2]**2) \
            * len(self.summed) / self.norm

    def r_factors(self, simulated):
        """R for amplitudes of the integrated intensities, and wR"""
        f = np.sqrt(np.maximum(self.summed, 0))
        f_c = np.sqrt(np.maximum(self.data.total(
            self.scale(simulated) * simulated), 0))
        return np.abs(f - f_c).sum() / f.sum(), \
            np.sqrt(self.misfit(simulated).mean())

    def r_curves(self, simulated):
        """sum of all differences between frames, relative to the counts"""
        return np.abs(self.measured - self.scale(simulated) * simulated).sum() \
            / np.abs(self.measured).sum()

    def equations(self, simulated, derivatives):
        """as for integrated intensities"""
        scale, whiten, residual = self.fitted(simulated)
        columns = whiten(derivatives * scale)
        base = np.linalg.qr(whiten(self.row_hats * simulated).T)[0]
        columns = columns - (columns @ base) @ base.T
        return columns @ columns.T / self.norm, \
            self.data.total(columns * residual).T / self.norm


def comparison(data, rc):
    """for single frames or for integrated intensities"""
    return (FrameComparison if data.by_frame else Comparison)(data, rc)


def mosaic_matrix(mosaic):
    """
    The symmetric matrix [3, 3] of six numbers xx, yy, zz, xy, xz, yz, in the
    orthogonal frame of the crystal (x along a, z along c*).  A tilt about the
    unit vector n has the half width |matrix n|, so the eigenvalues are the half
    widths for tilts about the principal axes, the eigenvectors.
    """
    xx, yy, zz, xy, xz, yz = mosaic
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def principal_widths(mosaic, sigma=None):
    """
    Half widths for tilts about the three principal axes, the largest first, the
    axes [3, 3] in rows, and uncertainties of the widths from those of the six
    numbers (covariance matrix)
    """
    value, vector = np.linalg.eigh(mosaic_matrix(mosaic))
    value, vector = value[::-1], vector.T[::-1]
    x, y, z = vector.T
    change = np.array([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z]).T
    error = None if sigma is None else np.sqrt(np.maximum(
        np.einsum('ni,ij,nj->n', change, sigma, change), 0))
    return value, vector, error


def tilt_axes(here, data):
    """
    The axis, in the frame of the crystal, about which a tilt moves each
    reflection through the Ewald sphere: at right angles to g and to the beam.
    A tilt about g has no effect.
    """
    g = deviation(here[0], here[4], data, data.hkl, data.centre)[1]
    axis = np.column_stack((g[:, 1], -g[:, 0], 0 * g[:, 0])) \
        / np.linalg.norm(g[:, :2], axis=1)[:, None]
    return np.einsum('nji,nj->ni', rotations(data, data.centre), axis)


def limited_blur(blur, step):
    """blur + step inside the limits; no half width can be negative"""
    blur, step = np.asarray(blur, dtype=float), np.asarray(step, dtype=float)
    new = blur + step
    if len(blur) == 3:
        mosaic = [np.clip(new[0], blur[0] / 3, min(3 * blur[0] + 0.005, WIDEST))]
    else:
        largest = np.abs(np.linalg.eigvalsh(mosaic_matrix(blur[:-2]))).max()
        value, vector = np.linalg.eigh(mosaic_matrix(new[:-2]))
        value = np.clip(value, 0, min(3 * largest + 0.005, WIDEST))
        m = (vector * value) @ vector.T
        mosaic = [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]]
    return np.array([
        *mosaic, np.clip(blur[-2] + np.clip(step[-2], -0.1, 0.1), -WIDEST, WIDEST),
        np.clip(new[-1], 0, 1)])


def blur_text(blur, covariance):
    """lines that describe the blur, with uncertainties"""
    sigma = np.sqrt(np.diag(covariance))
    bend = f"bending {blur[-2]:.4f} +/- {sigma[-2]:.4f} degrees for " \
        f"{100*blur[-1]:.0f} +/- {100*sigma[-1]:.0f}% of the crystal"
    if len(blur) == 3:
        return [f"Mosaic {blur[0]:.4f} +/- {sigma[0]:.4f}, {bend}"]
    width, axes, error = principal_widths(blur[:-2], covariance[:-2, :-2])
    return ["Mosaic, half widths of tilts about axes in the crystal (x = a, "
            "z = c*)"] + [
        f"  {w:.4f} +/- {e:.4f} degrees about {a[0]:+.2f} {a[1]:+.2f} {a[2]:+.2f}"
        for w, e, a in zip(width, error, axes)] + [
            bend[0].upper() + bend[1:]]


def blur_matrix(data, *blur):
    """
    A sparse matrix that changes simulated curves (rows) into those of a crystal
    with a range of orientations, and a beam with a range of directions.  blur is
    mosaic : half width of a Lorentzian, degrees, for tilts in all directions, or
        six numbers if it depends on the direction, see mosaic_matrix
    part_bent : this part of the crystal has another range of orientations, an
        exponential distribution about the rotation axis with a mean of
    bend : degrees of rotation.  It gives a tail on the same side for all
        reflections, whether they enter or leave the Ewald sphere.  Positive:
        at later frames.  The complete distribution has its mean at 0, since a
        constant shift belongs to the orientation.
    """
    *mosaic, bend, part_bent = blur
    mosaic = abs(mosaic[0]) if len(mosaic) == 1 else np.linalg.norm(
        data.axis @ mosaic_matrix(mosaic), axis=1)
    direction = -1 if data.step * bend < 0 else 1
    row_start, column, reflection, difference = frame_pairs(data)
    width = np.radians(mosaic) / abs(data.step) * np.hypot(1, data.path)
    width = np.maximum(width, 0.02)[:, None]
    tail = np.radians(abs(bend)) / abs(data.step)
    bent = tail > 1e-6 and part_bent > 0
    q = np.exp(-1 / tail) if bent else 0.0
    more = int(min(200, np.ceil(np.log(1e-5) / np.log(q)))) if q > 1e-9 else 1

    def twice(x):
        """second integral of the Lorentzian"""
        x = x / width
        return width * (x * np.arctan(x) - 0.5 * np.log1p(x**2)) / np.pi

    # The values depend only on the reflection and the difference between the
    # frames, so there is a table of them [n_reflections, n_differences].
    # Both distributions are linear between frames: the mean is right, and the
    # result is a smooth function even if a shift is a small part of a frame
    most = int(np.abs(difference).max())
    away = np.arange(-most - more - 1, most + 2) + part_bent * tail
    value = np.diff(twice(away), 2, axis=1)  # differences -most-more to most
    if bent:
        # sum over k = 0, 1, .. of q^k times the value at difference - 1 - k
        late = lfilter([0.0, 1.0], [1.0, -q], value, axis=1)
        value = (1 - part_bent * tail * (1 - q)) * value \
            + part_bent * tail * (1 - q)**2 * late
    return sparse.csr_matrix(
        (value[reflection, direction * difference + most + more], column, row_start),
        shape=(len(data.frame),) * 2)


def frame_pairs(data):
    """
    All pairs of rows (r, c) of the same reflection, sorted by r: the first pair
    of each r, then c, the reflection and the difference of the frames of each
    pair.  They are kept until the list of reflections changes.
    """
    if data.pairs is None or data.pairs[0] is not data.first:
        n = np.diff(data.first)
        each_row = np.repeat(n, n)
        row = np.repeat(np.arange(len(data.frame)), each_row)
        begin = np.append(0, np.cumsum(each_row))
        column = np.repeat(np.repeat(data.first[:-1], n), each_row) \
            + np.arange(len(row)) - np.repeat(begin[:-1], each_row)
        data.pairs = data.first, begin, column, data.reflection[row], \
            data.frame[row] - data.frame[column]
    return data.pairs[1:]


def blurred_rows(data, rows, blur=None):
    """rows [..., n_rows] with the blur in data"""
    matrix = blur_matrix(data, *(data.blur if blur is None else blur))
    return (matrix @ rows.reshape(-1, rows.shape[-1]).T).T.reshape(rows.shape)


def spread_thickness(t, spread):
    """
    Thicknesses and their weights for a crystal that is not flat, a normal
    distribution with standard deviation spread * t
    """
    if spread <= 0:
        return np.array([t]), np.ones(1)
    x, w = np.polynomial.hermite_e.hermegauss(5)
    return np.maximum(t * (1 + spread * x), 1.0), w / w.sum()


def beam_tilts(width):
    """
    Tilts of the beam (radians, about y) that represent its range of directions,
    a Lorentzian with about this half width at half maximum (degrees).

    Only directions at right angles to the movement of the reflections matter.
    Along the movement a different direction is the same as another time, and
    has no effect on the sum over the complete rocking curve.
    """
    if width <= 0:
        return np.zeros(1)
    return np.radians(width) * np.concatenate((-np.array(TILTS[:0:-1]), TILTS))


def tilt_weights(tilts, width):
    """
    Weights of these tilts for a Lorentzian of this width (degrees), and their
    derivatives.  The intensity is taken as linear between the tilts and
    constant outside.  When the width is refined only the weights change, so
    the misfit is a smooth function of it.
    """
    if len(tilts) == 1:
        return np.ones(1), np.zeros(1)

    def weights(g):
        # integrals of the distribution, and of x times it, up to each tilt
        part = np.arctan(tilts / g) / np.pi
        first = g / (2 * np.pi) * np.log(tilts**2 + g**2)
        share = (np.diff(first) - tilts[:-1] * np.diff(part)) / np.diff(tilts)
        w = np.append(np.diff(part) - share, 0) + np.append(0, share)
        w[[0, -1]] += 0.5 - part[-1]
        return w

    g = np.radians(width)
    return weights(g), (weights(1.01 * g) - weights(0.99 * g)) / (0.02 * width)


def tilt_sums(here, data, thickness, blur=True):
    """
    Integrated intensities [n_tilts, n_thickness, n], or those of each frame
    [n_tilts, n_thickness, n_rows] if these are fitted
    """
    if data.by_frame:
        rows = simulate(here, data, thickness, 2.0, data.tilts).astype(float)
        return blurred_rows(data, rows) if blur else rows
    return np.array([data.total(x.astype(float)) for x in
                     simulate(here, data, thickness, 1.0, data.tilts)])


def spread_sums(here, data, thickness, width, blur=True):
    """
    Intensities as in tilt_sums [n_thickness, n] averaged over the directions of
    the beam, and their derivatives for the width
    """
    weight, change = tilt_weights(data.tilts, width)
    sums = tilt_sums(here, data, thickness, blur)
    return np.tensordot(weight, sums, 1), np.tensordot(change, sums, 1)


def simulate_at(here, data, values, t, spread, width=0.0, blur=None):
    """
    Integrated intensities for these variables, and their derivatives for the
    thickness and (those that are not zero) the spread of thickness and the
    angular width of the beam.  If single frames are fitted the intensities are
    those of each frame, with this blur (default data.blur), and its
    parameters (3 or 8) have derivatives too.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    rc.refined_variable = np.array(values, dtype=float)
    sim.update_variables(xtal, basis, rc)
    nodes, w = spread_thickness(t, spread)
    d_t = min(sim.THICKNESS_STEP, nodes[0] / 2)
    sums, wider = spread_sums(here, data, np.add.outer(
        [0, -d_t, d_t], nodes).ravel(), width, False)
    middle, less, more = sums.reshape(3, len(nodes), -1)
    slope = (more - less) / (2 * d_t)
    easy = [(w * nodes / t) @ slope]
    if spread > 0:
        easy.append((w * (nodes - t) / spread) @ slope)
    if width > 0:
        easy.append(w @ wider[:len(nodes)])
    now, easy = w @ middle, np.array(easy)
    if not data.by_frame:
        return now, easy
    blur = np.array(data.blur if blur is None else blur, dtype=float)
    lowest = np.full(len(blur), -np.inf)  # a bending can have both signs
    lowest[-1] = 0
    if len(blur) == 3:
        lowest[0] = 1e-4

    def slope_of(d):
        less = np.maximum(blur - d, lowest)
        return (blurred_rows(data, now, blur + d)
                - blurred_rows(data, now, less)) / (blur + d - less).sum()
    with ThreadPoolExecutor(WORKERS) as pool:
        change = list(pool.map(slope_of, np.diag(
            [1e-3] * (len(blur) - 1) + [0.01])))
    return blurred_rows(data, now, blur), \
        np.concatenate((blurred_rows(data, easy, blur), change))


def direct_slopes(here, data, values, t, spread, width, blur):
    """
    The derivatives of the first result of simulate_at for all variables, from
    the eigenvectors.  Those of the variables in GEOMETRY are zero.
    """
    nodes, w = spread_thickness(t, spread)
    tilts = np.outer(tilt_weights(data.tilts, width)[0], w)
    rows = derivatives(here, data, np.array(values, dtype=float), nodes, tilts,
                       2.0 if data.by_frame else 1.0, data.tilts).astype(float)
    return blurred_rows(data, rows, blur) if data.by_frame else data.total(rows)


def integrated(data, values):
    """sums over the frames, if the values are those of single frames"""
    return data.total(values) if data.by_frame else values


def equivalents(xtal, hkl):
    """a number for each group of reflections equivalent by symmetry"""
    turned = np.round(np.einsum('nj,sjk->nsk', hkl, xtal.symmetry_matrix)
                      ).astype(int)
    code = index_code(np.concatenate((turned, -turned), axis=1)).max(axis=1)
    return np.unique(code, return_inverse=True)[1].ravel()


def uncertainty(matrix, vector, group):
    """
    Covariance of the parameters from the scatter between reflections.
    Equivalent ones have the same error of the model, so they count as one
    measurement if there are enough of them.
    """
    n_p = len(matrix)
    if group.max() + 1 > 3 * n_p:
        vector = np.array([np.bincount(group, v) for v in vector.T]).T
    n = len(vector)
    inverse = np.linalg.pinv(matrix, hermitian=True)
    spread = vector - vector.mean(axis=0)
    return inverse @ (spread.T @ spread) @ inverse * n / max(n - n_p, 1)


def scan_thickness(here, data, scan, spread, width=0.0):
    """
    Misfit of each reflection [n_thickness, n] for the thicknesses in scan,
    for the values in rc.refined_variable
    """
    rc = here[6]
    sim.update_variables(here[0], here[1], rc)
    top = scan.max() * (1 + 3 * spread)
    grid = np.linspace(0, top, max(int(top / 50) + 1, 2))[1:]
    sums = spread_sums(here, data, grid, width)[0]
    sums = np.concatenate((np.zeros((1, sums.shape[1])), sums))
    grid, compare = np.append(0, grid), comparison(data, rc)
    result = []
    for t in scan:
        nodes, w = spread_thickness(t, spread)
        k = np.clip(np.searchsorted(grid, nodes) - 1, 0, len(grid) - 2)
        part = (nodes - grid[k]) / (grid[k+1] - grid[k])
        result.append(compare.misfit(
            (w * (1 - part)) @ sums[k] + (w * part) @ sums[k+1]))
    return np.array(result)


def start_refinement(here, data):
    """
    Clears the record of the refinement, and finds the best thickness if there
    is a range of them
    """
    bloch, cbed, rc = here[4:]
    n = len(data.hkl)
    cbed.weight = np.full(n, 1 / n)
    rc.fit_log, rc.param_log, rc.best_fit = [], [], np.inf
    data.by_frame = bool(rc.fit_frames)
    if rc.anisotropic_mosaic and not rc.fit_frames:
        raise ValueError("anisotropic_mosaic needs fit_frames = 1, integrated "
                         "intensities do not depend on it")
    if (rc.beam_spread > 0) != (len(data.tilts) > 1):
        data.tilts, data.blocks = beam_tilts(rc.beam_spread), None
    if data.blocks is None or bloch.strong_beam_indices is None:
        sim.prepare_crystal(*here[:3], bloch, rc)
        choose_beams(here, data, rc.min_strong_beams, 1.0, data.tilts.max())
        bloch.strong_beam_indices = []  # None: choose them again
    rc.best_t = 0
    if data.by_frame:
        data.path = path_ratio(here, data)
        if not data.aligned:
            t = rc.thickness[len(rc.thickness) // 2]
            align(here, data, t, rc.thickness_spread, rc.beam_spread)
        data.axis = tilt_axes(here, data)
        if rc.anisotropic_mosaic and len(data.blur) == 3:
            # the same in all directions, for a start
            data.blur = (data.blur[0],) * 3 + (0.0,) * 3 + data.blur[1:]
    if len(rc.thickness) > 1:
        foms = scan_thickness(here, data, rc.thickness, rc.thickness_spread,
                              rc.beam_spread)
        rc.best_t = int(np.argmin(foms.mean(axis=1)))
        if rc.thickness_scan is None:
            rc.thickness_scan = (np.copy(rc.thickness), foms)
        print(f"  Best thickness {rc.thickness[rc.best_t]/10:.1f} nm, figure "
              f"of merit {100*foms.mean(axis=1)[rc.best_t]:.2f}%")
        if rc.best_t in (0, len(rc.thickness) - 1):
            text = set_name(rc) + "The best thickness, " \
                f"{rc.thickness[rc.best_t]/10:g} nm, is at " \
                "the end of the range. Change initial_thickness or final_thickness"
            print(f"  ***{text}***")
            if text not in rc.warnings:
                rc.warnings.append(text)
    if rc.beam_spread > 0:
        find_width(here, data)


def path_ratio(here, data):
    """how much a tilt at right angles to the rotation axis moves each curve"""
    g = deviation(here[0], here[4], data, data.hkl, data.centre)[1]
    return g[:, 0] / np.where(np.abs(g[:, 1]) < 1e-6, 1e-6, g[:, 1])


def align(here, data, t, spread, width=0.0):
    """
    The blur of the curves, and a better orientation from complete curves: the
    centroid of a curve is not at the Bragg position if the curve is not
    symmetrical, because of dynamical diffraction or a bent crystal.  Each
    simulated curve is moved to agree with the experimental one, and this gives
    the Bragg positions for refine_orientation.  First only the shapes of the
    curves are compared, as wrong positions would give a wrong blur.
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    sim.update_variables(xtal, here[1], rc)
    nodes, w = spread_thickness(t, spread)
    final, best = FrameComparison(data, rc), (np.inf,)
    for cycle, loose in enumerate((10, 5, 2, 1, 1)):
        # a frame is typically a part of the width of a curve
        compare = FrameComparison(data, rc, loose * abs(np.degrees(data.step)) / 10)
        rows = w @ spread_sums(here, data, nodes, width, False)[0]

        def limited(p):
            return (min(abs(p[0]), WIDEST), float(np.clip(p[1], -WIDEST, WIDEST)),
                    float(np.clip(p[2], 0, 1)))

        def cost(p, rows=rows, compare=compare):
            return compare.misfit(blurred_rows(data, rows, limited(p))).mean()

        start = [data.blur] if cycle else [(0.01, 0.1, 0.4), (0.01, -0.1, 0.4)]
        found = min((minimize(cost, p, method='Nelder-Mead', options=dict(
            xatol=1e-3, fatol=1e-5, maxiter=80, initial_simplex=np.array(p)
            + [[0, 0, 0], [0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.15]]))
            for p in start), key=lambda x: x.fun)
        data.blur = tuple(float(x) for x in limited(found.x))
        curves = blurred_rows(data, rows)
        fom = final.misfit(curves).mean()
        print(f"  Orientation from complete curves, cycle {cycle}: figure of merit "
              f"{100*fom:.3f}%, mosaic {data.blur[0]:.4f}, bending "
              f"{data.blur[1]:.4f} degrees for {100*data.blur[2]:.0f}%")
        if fom < best[0]:
            best = fom, data.blur, np.copy(data.turn), np.copy(data.centre)
        if cycle == 4:
            break
        curves = curves * compare.scale(curves)
        shift, change = np.zeros(len(data.hkl)), slopes(data, curves)
        for i in range(len(shift)):
            k = slice(data.first[i], data.first[i+1])
            a = np.linalg.lstsq((np.array([curves[k], -change[k]])
                                 / final.sigma[k]).T,
                                data.counts[k] / final.sigma[k], rcond=None)[0]
            shift[i] = np.clip(a[1] / max(a[0], 0.2), -1, 1)
        # calculated position + shift
        data.centre = data.centre + bragg_error(xtal, bloch, data)[1] + shift
        refine_orientation(xtal, bloch, data, rc.orientation_window)
    _, data.blur, data.turn, data.centre = best
    data.path, data.aligned = path_ratio(here, data), True
    error = np.abs(bragg_error(xtal, bloch, data)[0])
    print(f"  Error of the positions {np.median(error):.4f} degrees, 90% below "
          f"{np.percentile(error, 90):.4f}")


def find_width(here, data):
    """
    The best angular width of the beam for the present structure and thickness.
    This needs only one simulation, as the tilts stay the same.  They are
    changed afterwards if they do not suit this width.
    """
    rc = here[6]
    for _ in range(4):
        nodes, w = spread_thickness(rc.thickness[rc.best_t], rc.thickness_spread)
        sums = np.tensordot(tilt_sums(here, data, nodes), w, (1, 0))
        compare, now = comparison(data, rc), np.degrees(data.tilts.max()) / TILTS[-1]
        widths = now * np.geomspace(0.25, 4, 81)
        foms = [compare.misfit(tilt_weights(data.tilts, x)[0] @ sums).mean()
                for x in widths]
        rc.beam_spread = float(widths[np.argmin(foms)])
        if 0.7 < rc.beam_spread / now < 1.4:
            break
        data.tilts, data.blocks = beam_tilts(rc.beam_spread), None
        choose_beams(here, data, rc.min_strong_beams, 1.0, data.tilts.max())
    print(f"  Best angular width of the beam {rc.beam_spread:.4f} degrees, "
          f"figure of merit {100*min(foms):.2f}%")


def start_together(here, sets):
    """
    start_refinement for several data sets, sets = [(here, data), ...].  The
    variables are those in here, and displacement parameters can have a
    different value for each data set.
    """
    xtal, basis, _, _, _, cbed, rc = here
    values = np.array(rc.refined_variable, dtype=float)
    for h, _ in sets:
        mine = h[6]
        for name in ("refine_mode", "scatter_factor_method", "n_variables",
                     "refined_variable_type", "refined_variable_scale",
                     "atom_refine_flag", "atom_refine_vec", "variable_data",
                     "structure_factor_names", "neutral_atom", "neutral_group",
                     "exchange"):
            setattr(mine, name, getattr(rc, name))
        h[0].structure_factors = copy.deepcopy(xtal.structure_factors)
        h[1].multiplicity = basis.multiplicity
        if rc.stages:  # continue from the stage before
            mine.thickness, mine.n_thickness = np.array([mine.refined_thickness]), 1
            h[4].strong_beam_indices = None
        for i, typ in enumerate(rc.refined_variable_type):
            if rc.variable_data[i] == mine.data_number:
                j = rc.atom_refine_flag[i]
                values[i] = px.equivalent_b(h[0], h[1].u_aniso)[j] if typ == 22 \
                    else h[1].u_aniso[j][((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                          (1, 2))[typ - 23]]
    for h, data in sets:
        print(f"Data set {h[6].data_number}")
        h[6].refined_variable = np.copy(values)
        sim.update_variables(h[0], h[1], h[6])
        start_refinement(h, data)
    rc.refined_variable = values
    sim.update_variables(xtal, basis, rc)
    rc.fit_log, rc.param_log, rc.best_fit, rc.best_t = [], [], np.inf, 0
    n = sum(len(data.hkl) for _, data in sets)
    cbed.weight = np.full(n, 1 / n)


class Part:
    """
    One data set in a refinement: its thickness, spread of thickness, width of
    the beam and blur of the curves, and the simulation for these.  For
    several data sets each has a number of reflections, and share is the
    fraction of all of them.  place has the position of its own parameters, in
    the order of easy, in the list of all.
    """

    def __init__(self, here, data, share, values):
        rc = here[6]
        self.here, self.data, self.share = here, data, share
        self.compare = comparison(data, rc)
        self.n_s, self.n_b = int(rc.thickness_spread > 0), int(rc.beam_spread > 0)
        self.own = tuple(float(x) for x in (
            rc.thickness[rc.best_t], rc.thickness_spread, rc.beam_spread)) \
            + (np.array(data.blur),)
        self.now, self.easy = self.simulate(values, self.own)
        self.raw = self.place = None
        self.mine = np.array([rc.applies(i) for i in range(rc.n_variables)])

    def simulate(self, values, own):
        """intensities, and derivatives for the parameters in own"""
        return simulate_at(self.here, self.data, values, *own)

    def misfit(self, simulated=None):
        """of each reflection"""
        return self.compare.misfit(self.now if simulated is None else simulated)

    def moved(self, step):
        """own after this step of all parameters, within its limits"""
        t, spread, width, blur = self.own
        step = step[self.place]
        return (max(t + step[0], 20.0),
                float(np.clip(spread + step[1], 0.01, 0.6)) if self.n_s else 0,
                float(np.clip(width + step[1+self.n_s], width / 3, 3 * width))
                if self.n_b else 0.0,
                limited_blur(blur, step[-len(blur):]) if self.data.by_frame
                else blur)

    def text(self):
        """R factors"""
        r, wr = self.compare.r_factors(self.now)
        return f"R = {100*r:.2f}%, wR = {100*wr:.2f}%" + (
            f", R of the curves = {100*self.compare.r_curves(self.now):.2f}%"
            if self.data.by_frame else "")

    def rest(self, covariance):
        """own, as text"""
        t, spread, width, blur = self.own
        covariance = covariance[np.ix_(self.place, self.place)]
        sigma = np.sqrt(np.diag(covariance))
        return f"  Thickness {t/10:.2f} +/- {sigma[0]/10:.2f} nm" + (
            f", spread {100*spread:.1f} +/- {100*sigma[1]:.1f}%"
            if self.n_s else "") + (
            f"\n  Angular width of the beam {width:.4f} +/- "
            f"{sigma[self.n_s+1]:.4f} degrees" if self.n_b else "") + (
            "".join("\n  " + line for line in blur_text(
                blur, covariance[-len(blur):, -len(blur):]))
            if self.data.by_frame else "")

    def find_derivatives(self, values):
        """of the intensities for all variables"""
        rc, basis, n_v = self.here[6], self.here[1], len(values)
        self.raw = np.zeros((n_v, len(self.now)))
        direct = self.mine & ~np.isin(rc.refined_variable_type, GEOMETRY)
        if np.count_nonzero(direct) < DIRECT:
            direct[:] = False
        else:
            print(f"  Finding derivatives of {np.count_nonzero(direct)} variables")
            self.raw[direct] = direct_slopes(self.here, self.data, values,
                                             *self.own)[direct]
        for i in np.flatnonzero(self.mine & ~direct):
            print(f"  Finding derivative, variable {i+1} of {n_v}: "
                  f"{sim.variable_label(basis, rc, i)}")
            d, trial = 0.02 * rc.refined_variable_scale[i], np.copy(values)
            trial[i] += d
            if np.any(sim.within_limits(basis, rc, trial) != trial):
                d = -d
                trial[i] = values[i] + d
            self.raw[i] = (self.simulate(trial, self.own)[0] - self.now) / d


def all_equations(parts, size):
    """
    Least-squares matrix for all parameters, and vector for each reflection, of
    all data sets together
    """
    matrix, vectors = np.zeros((size, size)), []
    for p in parts:
        k = np.append(np.arange(len(p.raw)), p.place)
        one, vector = p.compare.equations(p.now, np.concatenate((p.raw, p.easy)))
        matrix[np.ix_(k, k)] += p.share * one
        vectors.append(np.zeros((len(vector), size)))
        vectors[-1][:, k] = p.share * vector
    return matrix, np.concatenate(vectors)


def refine(here, data, max_cycles=30):
    """
    Refines all variables, the thickness, its spread and the angular width of
    the beam together by least squares (Levenberg-Marquardt) on the integrated
    intensities, or on every frame if rc.fit_frames = 1.  As in
    sim.refine_together the derivatives are calculated at the start and at the
    end, and corrected after each step in between.

    data : a data set, or a list of (here, data) for several of them, see
    start_together.  The figure of merit is then the mean for all reflections.
    """
    xtal, basis, _, _, _, cbed, rc = here
    sets = data if isinstance(data, list) else [(here, data)]
    best = np.array(rc.refined_variable, dtype=float)
    hkl = np.concatenate([d.hkl for _, d in sets])
    parts = [Part(h, d, len(d.hkl) / len(hkl), best) for h, d in sets]
    group = equivalents(xtal, hkl)
    n_v, n_t = rc.n_variables, len(parts)
    size = n_v + n_t  # all thicknesses are in front of the other parameters
    for k, p in enumerate(parts):
        p.place = np.append(n_v + k, np.arange(size, size + len(p.easy) - 1))
        size += len(p.easy) - 1

    def figure_of_merit(simulated=None):
        return sum(p.share * p.misfit(None if simulated is None else
                                      simulated[k][0]).mean()
                   for k, p in enumerate(parts))

    def count():
        """simulations, of all data sets"""
        if n_t > 1:
            rc.iter_count = sum(p.here[6].iter_count for p in parts)
        return rc.iter_count

    def text():
        """R factors: on the same line if there is one data set"""
        return parts[0].text() if n_t == 1 else "".join(
            f"\n  Data set {k+1}: {p.text()}" for k, p in enumerate(parts))

    def rest():
        return "\n".join((f"  Data set {k+1}\n" if n_t > 1 else "")
                         + p.rest(covariance) for k, p in enumerate(parts))

    fom = figure_of_merit()
    print(f"  At the start: figure of merit {100*fom:.3f}%, "
          f"{len(hkl)} reflections"
          + (f", {sum(len(p.now) for p in parts)} frames of them"
             if parts[0].data.by_frame else "") + (", " if n_t == 1 else "")
          + text())
    sim.print_values(basis, rc, best)
    fresh, again, damping, small = True, True, 1e-3, 0.2 * abs(rc.precision)
    for _ in range(max_cycles):
        fresh = again
        if fresh:
            for p in parts:
                p.find_derivatives(best)
            again = False
        for p in parts:
            p.here[6].refined_variable = np.copy(best)
            sim.update_variables(p.here[0], p.here[1], p.here[6])
        rc.refined_variable = np.copy(best)
        sim.update_variables(xtal, basis, rc)
        matrix, vector = all_equations(parts, size)
        covariance = uncertainty(matrix, vector, group)
        sigma, accepted = np.sqrt(np.diag(covariance)), False
        for _ in range(5):
            trial, step = sim.limited_step(basis, rc, best, matrix,
                                           vector.sum(axis=0), damping, n_t=n_t)
            # nothing to gain, or only what a smaller step would give?
            if damping < 0.02 and 2 * step @ vector.sum(axis=0) \
                    - step @ matrix @ step < 0.1 * small:
                break
            own = [p.moved(step) for p in parts]
            new = [p.simulate(trial, x) for p, x in zip(parts, own)]
            result = figure_of_merit(new)
            if result <= fom:
                accepted = True
                break
            print(f"  {count():3d}: figure of merit {100*result:.3f}%, "
                  "not better")
            damping = max(10 * damping, 1e-2)
            if not fresh or result - fom < small:
                break
        gain, last = fom - result if accepted else 0.0, best
        if accepted:
            for p, x, (now, easy) in zip(parts, own, new):
                # its derivatives for variables of other data sets stay zero
                sim.correct_derivatives(
                    sigma[:n_v], p.raw, np.where(p.mine, step[:n_v], 0),
                    now - p.now - step[p.place] @ p.easy)
                p.own, p.now, p.easy = x, now, easy
            best, fom = trial, result
            damping = max(damping / 10, 1e-6)
            rc.fit_log.append(fom)
            rc.param_log.append(np.copy(best))
            print("-------------------------------")
            print(f"Cycle {len(rc.fit_log)}, {count()} simulations")
            print(f"  Figure of merit {100*fom:.3f}%, improvement "
                  f"{100*gain:.4f}%" + (", " if n_t == 1 else "") + text())
            print(rest())
            sim.print_values(basis, rc, best, last, sigma)
        done = gain < small and np.all(np.abs(best - last) < 0.2 * sigma[:n_v])
        if done and fresh:
            break
        if done or not accepted:
            if fresh:  # no improvement with new derivatives
                break
            again = True
    else:
        print("  ***Not converged, please start again from these values***")

    # the result, as sim.refine_together leaves it
    if not rc.fit_log:
        rc.fit_log, rc.param_log = [fom], [np.copy(best)]
    matrix, vector = all_equations(parts, size)
    covariance = uncertainty(matrix, vector, group)
    sigma = np.sqrt(np.diag(covariance))
    inverse = np.linalg.pinv(matrix, hermitian=True)
    count()
    for h, p in [(here, parts[0])] + [(p.here, p) for p in parts] * (n_t > 1):
        own = h[6]
        own.refined_variable, own.best_var = np.copy(best), np.copy(best)
        sim.update_variables(h[0], h[1], own)
        own.covariance, own.refined_variable_sigma = covariance, sigma[:n_v]
        own.best_fit, own.correlation = fom, (covariance / (
            np.outer(sigma, sigma) + 1e-30))[:n_v, :n_v]
        own.specific = 1 / np.sqrt(np.maximum(
            np.diag(matrix) * np.diag(inverse), 1))[:n_v]
        # what each data set has on its own
        own.refined_thickness, own.thickness_spread, own.beam_spread, blur = p.own
        mine = sigma[p.place]
        own.thickness_sigma = mine[0]
        own.spread_sigma = mine[1] if p.n_s else 0.0
        own.beam_sigma = mine[1+p.n_s] if p.n_b else 0.0
        own.pattern_fom = p.misfit()
        p.data.blur = tuple(blur)
        if p.data.by_frame:
            k = p.place[-len(blur):]
            p.data.blur_sigma = covariance[np.ix_(k, k)]
        p.data.simulated = integrated(p.data, p.now * p.compare.scale(p.now))
    rc.pattern_fom = np.concatenate([p.misfit() for p in parts])
    print(rest())
    nothing = [name for name, x in zip(st.variable_names(basis, rc)[0],
                                       np.diag(matrix)) if x < 1e-12]
    if nothing:
        rc.warnings.append("These variables have no effect on the data and "
                           "were not refined: " + ", ".join(nothing))
        print("  ***" + rc.warnings[-1] + "***")


def check_beams(here, data):
    """
    Compares the simulation with one that has twice as many beams, from a
    pool with 1.5 times the range of deviation parameters and a larger range
    of |g|, and gives a warning if they are different.  Returns the R factor between them.
    """
    bloch, rc = here[4], here[6]
    t = [rc.thickness[rc.best_t]]
    one = data.total(simulate(here, data, t))[0]
    blocks, table, n = data.blocks, data.table, bloch.n_beams
    limit = rc.g_limit
    # a large cell has too many reflections for the full range
    enough = min(LARGEST, 19 / here[0].cell_volume**(1/3))
    rc.g_limit = 1.25 * (max(limit, 2 * np.pi * enough) if limit > 1e-9
                         else 2 * np.pi * LARGEST)
    choose_beams(here, data, max(2 * n, n + 40), 1.5)
    rc.g_limit = limit
    more, number = data.total(simulate(here, data, t))[0], bloch.n_beams
    data.blocks, data.table, bloch.n_beams = blocks, table, n
    r = np.abs(np.sqrt(one) - np.sqrt(more)).sum() / np.sqrt(more).sum()
    print(f"Number of beams: with {number} instead of {n} the amplitudes change "
          f"by {100*r:.2f}% (R factor)")
    if r > 0.01:
        rc.warnings.append(
            set_name(rc) + f"There are too few beams: with {number} the simulation changes by "
            f"{100*r:.1f}% (R factor). Increase min_strong_beams or g_limit")
    return r


# ---------------------------------------------------------------------------
# rocking curves and output
# ---------------------------------------------------------------------------
def blurred(data, g, rows, constant, mosaic):
    """
    Simulated rocking curves with the width that experimental ones have: a
    Lorentzian, with a constant part (1/A) and one from the angular width of the
    beam and the mosaic spread of the crystal (degrees), half widths
    """
    result = np.zeros(len(rows))
    size = 2 * np.pi * constant \
        + np.radians(mosaic) * np.linalg.norm(g[:, :2], axis=1)
    frames = size / (np.abs(g[:, 1]) * data.step)
    for i, width in enumerate(frames):
        k = slice(data.first[i], data.first[i+1])
        f = data.frame[k].astype(float)
        # the part of the Lorentzian that is in each frame
        x = np.arctan((np.subtract.outer(f, f) + [[[0.5]], [[-0.5]]])
                      / max(width, 0.02)) / np.pi
        result[k] = (x[0] - x[1]) @ rows[k]
    return result


def fit_curves(here, data, strongest=150):
    """
    Finds the width of the rocking curves, from the strongest reflections.  It
    is not used in the refinement, but if single frames are fitted it is
    already known.  Returns the constant part (1/Angstrom) and
    the angle (degrees), see blurred, and all curves on the scale of the experiment.
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    if data.by_frame:
        now = simulate_at(here, data, rc.refined_variable, rc.refined_thickness,
                          rc.thickness_spread, rc.beam_spread)[0]
        return 0.0, float(np.mean(principal_widths(data.blur[:-2])[0])) if len(
            data.blur) > 3 else data.blur[0], now * comparison(data, rc).scale(now)
    nodes, w = spread_thickness(rc.refined_thickness, rc.thickness_spread)
    # single frames need more angles
    rows = w @ simulate(here, data, nodes, 2.0,
                        data.tilts)
    rows = np.tensordot(tilt_weights(data.tilts, rc.beam_spread)[0], rows, 1)
    g = deviation(xtal, bloch, data, data.hkl, data.centre)[1]
    total = data.total(data.counts)
    part = Rotation(**{k: getattr(data, k) for k in
                       Rotation.__dataclass_fields__})
    keep = np.zeros(len(total), dtype=bool)
    keep[np.argsort(-total)[:strongest]] = True
    chosen = rows[keep[data.reflection]]
    part.select(keep)

    def cost(p):
        curve = blurred(part, g[keep], chosen, *np.abs(p) * [1e-3, 0.1])
        f = np.repeat(part.total(part.counts) / part.total(curve),
                      np.diff(part.first))
        size = np.repeat(np.sqrt(part.total(part.counts**2)),
                         np.diff(part.first))
        return np.sum(((f * curve - part.counts) / size)**2)

    best = minimize(cost, [0.2, 0.1], method='Nelder-Mead',
                    options=dict(xatol=0.01, fatol=1e-3)).x
    constant, mosaic = np.abs(best) * [1e-3, 0.1]
    curves = blurred(data, g, rows, constant, mosaic)
    curves *= np.repeat(data.simulated / data.total(curves), np.diff(data.first))
    print(f"Width of the rocking curves: {1000*constant:.2f}e-3 1/Å and "
          f"{mosaic:.4f} degrees from the beam and the mosaic spread (half widths)"
          + (", in addition to beam_spread" if rc.beam_spread > 0 else ""))
    return constant, mosaic, curves


def save(here, data, curves):
    """
    Tables of the reflections, with the frame where each one should be and
    where it was seen, of the orientation of each frame, and of the curves
    """
    xtal, bloch, rc = here[0], here[4], here[6]
    name, folder = sim.output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    angle, frames = bragg_error(xtal, bloch, data)
    compare = Comparison(data, rc)
    g = np.linalg.norm(data.hkl @ xtal.t_mat_cr2or.T, axis=1) / (2 * np.pi)
    np.savetxt(path + "_reflections.txt", np.column_stack((
        data.hkl, g, data.centre + 1, data.centre + frames + 1, angle,
        compare.measured, compare.error, data.simulated,
        (data.simulated - compare.measured) * np.sqrt(compare.weight))),
        fmt="%4d %4d %4d %8.4f %9.2f %9.2f %9.4f %12.5g %11.4g %12.5g %7.1f",
        header="h k l, |g| (1/A), frame observed and calculated (from 1), "
        "difference (degrees), intensity observed, sigma, calculated, "
        "difference / error")
    np.savetxt(path + "_orientation.txt", np.column_stack((
        np.arange(len(data.angle)) + 1, np.degrees(data.angle),
        np.degrees(data.turn), rotations(data, np.arange(
            len(data.angle))).reshape(-1, 9))), fmt="%6d" + "%11.5f" * 12,
        header="frame, nominal angle, corrections about x (the rotation axis) "
        "and y (degrees), matrix from the orthogonal frame of the crystal "
        "(x along a, z along c*) to x, y, z in three rows. Beam along -z")
    np.savetxt(path + "_curves.txt", np.column_stack((
        data.hkl[data.reflection], data.frame + 1, data.counts, data.error,
        curves)), fmt="%4d %4d %4d %6d %12.5g %11.4g %12.5g",
        header="h k l, frame, intensity observed, sigma, calculated")
    print(f"Tables: {path}_reflections.txt, _orientation.txt, _curves.txt")


def usable(data):
    """
    True for reflections that were recorded completely.  Those that move nearly
    parallel to the Ewald sphere are in hundreds of frames, and their Bragg
    position and intensity depend too much on the orientation.
    """
    low = np.minimum.reduceat(data.frame, data.first[:-1])
    high = np.maximum.reduceat(data.frame, data.first[:-1])
    return (data.centre - low > 1) & (high - data.centre > 1) \
        & (data.total(data.counts) > 0) & (data.total(data.error**2) > 0)


def crossing_speed(xtal, bloch, data):
    """how directly each reflection crosses the Ewald sphere, 1 = at 90 degrees"""
    g = deviation(xtal, bloch, data, data.hkl, data.centre)[1]
    return np.abs(g[:, 1]) / np.linalg.norm(g[:, :2], axis=1)


def prepare(here):
    """reads a data set, and finds its orientation, thickness and beams"""
    xtal, basis, cell, _, bloch, _, rc = here
    sim.prepare_crystal(xtal, basis, cell, bloch, rc)
    data = load(xtal, bloch, rc)
    n = len(data.hkl)
    data.select(usable(data), "incomplete")
    if n - len(data.hkl):
        print(f"  {n - len(data.hkl)} of {n} reflections were not recorded "
              "completely, not used")
    find_orientation(xtal, bloch, data, rc.orientation_window)
    slow = crossing_speed(xtal, bloch, data) < SLOWEST
    if slow.any():
        print(f"  {slow.sum()} reflections are nearly parallel to the Ewald "
              "sphere and not used for the refinement")
        data.select(~slow, "grazes the Ewald sphere")
    if len(data.hkl) < 5:
        raise ValueError("Too few reflections")
    start_refinement(here, data)
    print(f"  {len(data.hkl)} reflections, {bloch.n_beams} beams on average, "
          f"{len(data.blocks)} parts of the rotation")
    check_beams(here, data)
    return data


def compare_only(here, data):
    """refine_mode S: no refinement"""
    rc = here[6]
    now, _ = simulate_at(here, data, [], rc.thickness[rc.best_t],
                         rc.thickness_spread, rc.beam_spread)
    compare = comparison(data, rc)
    data.simulated = integrated(data, now * compare.scale(now))
    rc.refined_thickness = rc.thickness[rc.best_t]
    r, wr = compare.r_factors(now)
    print(f"Simulation: R = {100*r:.2f}%, wR = {100*wr:.2f}%" + (
        f", R of the curves = {100*compare.r_curves(now):.2f}%"
        if data.by_frame else ""))


def finish(here, data, scan):
    """everything that is written for each data set; scan: thicknesses"""
    rc = here[6]
    if scan is not None:
        if len(scan) < 4:
            scan = rc.refined_thickness * np.linspace(0.6, 1.4, 17)
        rc.thickness_final = (scan, scan_thickness(
            here, data, scan, rc.thickness_spread, rc.beam_spread))
    data.width = fit_curves(here, data)
    save(here, data, data.width[2])
    if rc.plot_curves:
        report.write_curves(here, data)


def run(here):
    """
    Everything for cRED data: orientation, stages of the refinement and
    results.  Returns the data, a list if there are several data sets.
    """
    xtal, basis, rc = here[0], here[1], here[6]
    start, sets = time.time(), []
    for h in separate(here):
        if rc.data_sets:
            print("-------------------------------")
            print(f"Data set {h[6].data_number} of {len(rc.data_sets)}: "
                  f"{h[6].cred_file}")
        sets.append((h, prepare(h)))
    result = [data for _, data in sets] if rc.data_sets else sets[0][1]
    if rc.refine_mode == 'S':
        for h, data in sets:
            compare_only(h, data)
            finish(h, data, None)
        return result
    scans = [np.copy(h[6].thickness) for h, _ in sets]
    if rc.data_sets:
        st.run_stages(here, lambda h: start_together(h, sets),
                      lambda h: refine(h, sets))
    else:
        st.run_stages(here, lambda h: start_refinement(h, result),
                      lambda h: refine(h, result))
    st.keep_result(rc)
    sim.save_structure(xtal, basis, rc)
    if xtal.structure_factors:
        pot.save_maps(here)
    for (h, data), scan in zip(sets, scans):
        if rc.data_sets:
            print("-------------------------------")
            print(f"Data set {h[6].data_number}")
            h[6].stages, h[6].charge_sigma = rc.stages, rc.charge_sigma
            st.keep_result(h[6])
            h[6].misfit_final = h[6].pattern_fom.mean()
            name, folder = sim.output_names(h[0], h[6])
            px.write_cif(os.path.join(folder, name + "_refined.cif"), h[0], h[1],
                         h[6])
        finish(h, data, scan)
    report.write_cred_report(here, sets, time.time() - start)
    return result
