# -*- coding: utf-8 -*-
"""
Rocking curves from the detector frames of a cRED experiment.  The unit cell and
the orientation come from PETS; everything else is measured here, so nothing
depends on the settings of an integration that was done before.

Frames          reads the frames
find_geometry   from g-vectors to pixels
predict         all reflections that cross the Ewald sphere, and their frames
integrate       intensity of each reflection in each frame
run             everything, called by cred.load

Pixels are [row, column] = [y, x] and their centres have whole numbers.
"""
import glob
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import least_squares
from pylix_modules import cred

HALF = 14  # pixels, half the size of the area around a spot
GAP = 2.5  # pixels between the spot and its background
MARGIN = 0.5  # degrees on each side of a reflection
WIDTH = 0.004  # 1/Angstrom, deviation parameter where a curve ends
LONGEST = 40  # frames, half the length of a curve
TAIL = 0.02  # part of a spot that may be found in one next to it
SUB = (np.arange(4) - 1.5) / 4  # parts of a pixel, for the edge of a spot


class Frames:
    """
    The frames, in the order of their names, as a sequence of arrays.  name is a
    pattern like 'frames/*.tif', or a .npy file with all frames.  They stay in
    memory if they are not too large.
    """

    def __init__(self, name, largest=3e9):
        self.stack, self.files, self.kept = None, [], {}
        if name.lower().endswith('.npy'):
            if not os.path.isfile(name):
                raise ValueError(f"There is no file {name}")
            self.stack = np.load(name, mmap_mode='r')
            self.number, self.shape = len(self.stack), self.stack.shape[1:]
            return
        self.files = sorted(glob.glob(name))
        if not self.files:
            raise ValueError(f"There are no frames {name}")
        first = self.read(self.files[0])
        self.number, self.shape = len(self.files), first.shape
        self.keep = first.nbytes * self.number < largest

    @staticmethod
    def read(path):
        """one file"""
        if path.lower().endswith(('.tif', '.tiff')):
            try:
                import tifffile
            except ImportError as error:
                raise ImportError("Reading .tif frames needs the package "
                                  "tifffile: pip install tifffile") from error
            image = tifffile.imread(path)
        else:
            try:
                import fabio
            except ImportError as error:
                raise ImportError(f"Reading {path} needs the package fabio: "
                                  "pip install fabio") from error
            image = fabio.open(path).data
        if image.ndim != 2:
            raise ValueError(f"{path} is not a single image")
        return image

    def __len__(self):
        return self.number

    def __getitem__(self, i):
        if self.stack is not None:
            return np.asarray(self.stack[i], dtype=np.float32)
        if i in self.kept:
            return self.kept[i].astype(np.float32)
        image = self.read(self.files[i])
        if image.shape != self.shape:
            raise ValueError(f"{self.files[i]} has another size")
        if self.keep:
            self.kept[i] = image
        return image.astype(np.float32)


def each(function, items):
    """function of all items, in parallel and in order"""
    with ThreadPoolExecutor(cred.WORKERS) as pool:
        return list(pool.map(function, items))


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
class Geometry:
    """
    Position on the detector of a g-vector: a matrix [2, 2] with the camera
    length, the direction of the rotation axis and distortions, a centre that
    can drift during the rotation, and a radial distortion.
    """

    def __init__(self, matrix, centre, n_frames):
        self.start = np.asarray(matrix, dtype=float)
        self.n_frames = n_frames
        # centre, linear and quadratic drift, change of the matrix, radial term
        self.values = np.array([*centre, 0, 0, 0, 0, 1, 0, 0, 1, 0], dtype=float)

    def centre(self, frame):
        """position (x, y) of the direct beam, [n, 2]"""
        t = 2 * np.asarray(frame, dtype=float)[:, None] / self.n_frames - 1
        v = self.values
        return v[:2] + v[2:4] * t + v[4:6] * t**2

    def __call__(self, g, frame, values=None):
        """x and y for g-vectors [n, 3] (with 2 pi) at these frames, [n, 2]"""
        if values is not None:
            self.values = np.asarray(values)
        v = self.values
        away = g[:, :2] / (2 * np.pi) @ (self.start @ v[6:10].reshape(2, 2)).T
        away = away * (1 + 1e-6 * v[10] * np.sum(away**2, axis=1))[:, None]
        return self.centre(frame) + away


def direct_beam(frames):
    """centre of the brightest spot, from ten frames"""
    image = sum(frames[i] for i in np.linspace(0, len(frames) - 1, 10).astype(int))
    y, x = np.unravel_index(np.argmax(uniform_filter(image, 5)), image.shape)
    for _ in range(5):
        i, j = int(round(y)), int(round(x))
        a, b = max(i - 6, 0), max(j - 6, 0)
        part = image[a:i+7, b:j+7]
        part = np.maximum(part - 0.2 * part.max(), 0)
        y = a + part.sum(1) @ np.arange(len(part)) / part.sum()
        x = b + part.sum(0) @ np.arange(part.shape[1]) / part.sum()
    return np.array([x, y])


def spot_centres(frames, frame, position, half=4):
    """
    Centroids of the spots near these positions [n, 2] = x, y, their counts
    above the background, and nan if they are too close to the edge
    """
    result = np.full((len(frame), 3), np.nan)
    away = np.arange(-half, half + 1)

    def one(f):
        image = frames[f]
        for n in np.flatnonzero(frame == f):
            x, y = np.round(position[n]).astype(int)
            if min(x, y) < half or y >= image.shape[0] - half \
                    or x >= image.shape[1] - half:
                continue
            part = image[y-half:y+half+1, x-half:x+half+1].astype(float)
            part = part - np.percentile(part, 60)
            total = part.sum()
            part = np.maximum(part - 0.05 * part.max(), 0)
            if part.sum() > 0:
                result[n] = (x + part.sum(0) @ away / part.sum(),
                             y + part.sum(1) @ away / part.sum(), total)
    each(one, np.unique(frame))
    return result


def find_geometry(xtal, bloch, rc, data, frames):
    """
    The positions of spots on the detector.  The reflections in data should be
    strong ones.  Their g-vectors are known, and so is the size of a pixel, but
    the direction of the rotation axis and whether the image is a mirror image
    are not always written in the same way.  So all directions are tried, and
    the one that has spots at the calculated positions is refined.
    """
    if rc.pixel_size <= 0:
        raise ValueError("To integrate the frames pixel_size is needed, 1/Å for "
                         "each pixel (aperpixel in the .pts file of PETS)")
    counts = data.total(data.counts)
    strong = np.sort(np.argsort(-counts)[:400])
    frame = np.clip(np.round(data.centre[strong]).astype(int), 0, len(frames) - 1)
    g = cred.deviation(xtal, bloch, data, data.hkl[strong], frame)[1]
    centre = np.array(rc.beam_centre, dtype=float) if np.any(rc.beam_centre) \
        else direct_beam(frames)
    height, width = frames.shape

    # a smooth image, so that the first direction needs not be exact
    chosen = np.unique(frame)
    smooth = dict(zip(chosen, each(
        lambda f: uniform_filter(np.minimum(frames[f], 1000), 5), chosen)))
    found = []
    for mirror in (1, -1):
        for angle in np.arange(0, 360, 0.5):
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            matrix = np.array([[c, -s * mirror], [s, c * mirror]]) / rc.pixel_size
            x, y = np.round(centre + g[:, :2] / (2 * np.pi) @ matrix.T
                            ).astype(int).T
            inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
            if inside.sum() < 0.3 * len(g):
                continue
            values = np.array([smooth[f][i, j] for f, i, j in zip(
                frame[inside], y[inside], x[inside])])
            found.append((np.mean(np.log1p(np.maximum(values, 0))), mirror, angle,
                          matrix))
    if not found:
        raise ValueError("The calculated spots are not on the detector. Is "
                         f"pixel_size = {rc.pixel_size} right?")
    best = max(found, key=lambda v: v[0])
    others = [v[0] for v in found if v[1] != best[1]
              or 5 < abs(v[2] - best[2]) < 355]
    geometry = Geometry(best[3], centre, len(frames))
    # first the few numbers that matter most
    free, start = [0, 1, 6, 7, 8, 9], np.copy(geometry.values)
    for step in range(5):
        seen = spot_centres(frames, frame, geometry(g, frame),
                            6 if step < 2 else 4)
        ok = np.isfinite(seen[:, 0]) & (seen[:, 2] > 0)
        if ok.sum() < 20:
            raise ValueError("No spots were found at the calculated positions")
        if step == 2:
            free = list(range(11))

        def difference(p):
            start[free] = p
            return ((geometry(g[ok], frame[ok], start) - seen[ok, :2])
                    ).ravel()
        fit = least_squares(difference, start[free], loss='soft_l1', f_scale=0.3,
                            x_scale=np.where(np.isin(free, (6, 7, 8, 9)), 0.01, 1))
        difference(fit.x)
    error = np.linalg.norm(difference(fit.x).reshape(-1, 2), axis=1)
    matrix = geometry.start @ geometry.values[6:10].reshape(2, 2)
    print(f"  Centre {geometry.values[0]:.2f}, {geometry.values[1]:.2f}, rotation "
          f"axis at {np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])) % 360:.2f} "
          f"degrees{', mirror image' if best[1] < 0 else ''}, pixel size "
          f"{1/np.sqrt(abs(np.linalg.det(matrix))):.6f} 1/Å")
    print(f"  Spots are {np.median(error):.2f} pixels from the calculated "
          f"positions (median), 90% below {np.percentile(error, 90):.2f}")
    if np.median(error) > 1 or best[0] < max(others, default=0) + 0.2:
        raise ValueError(
            "The spots are not at the calculated positions. Check pixel_size "
            f"({rc.pixel_size}), beam_centre and that cred_frames are those of "
            f"{rc.cred_file}")
    return geometry


# ---------------------------------------------------------------------------
# integration
# ---------------------------------------------------------------------------
def predict(xtal, bloch, data, largest):
    """
    All crossings of the Ewald sphere up to |g| = largest (1/Angstrom, without
    2 pi) that are recorded completely and are not too slow.  Returns indices,
    Bragg positions and half the number of frames of each curve.
    """
    size = [int(largest * np.linalg.norm(v)) for v in xtal.t_mat_c2o.T]
    hkl = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in size],
                               indexing='ij'), axis=-1).reshape(-1, 3)
    pure = np.all(np.abs(xtal.symmetry_matrix - np.eye(3)) < 1e-6, axis=(1, 2))
    phase = hkl @ xtal.symmetry_vector[pure].T
    hkl = hkl[np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1)]
    g_o = hkl @ xtal.t_mat_cr2or.T
    length = np.linalg.norm(g_o, axis=1)
    keep = (length > 0) & (length < 2 * np.pi * largest)
    hkl, g_o, length = hkl[keep], g_o[keep], length[keep]
    number = len(data.angle)
    up = cred.rotations(data, np.arange(number))[:, 2]
    which, position = [], []
    for part in np.array_split(np.arange(len(hkl)), len(hkl) // 5000 + 1):
        s = g_o[part] @ up.T - length[part, None]**2 / (2 * bloch.big_k_mag)
        i, f = np.nonzero(s[:, 1:] * s[:, :-1] < 0)
        which.append(part[i])
        position.append(f + s[i, f] / (s[i, f] - s[i, f+1]))
    hkl, position = hkl[np.concatenate(which)], np.concatenate(position)
    g = cred.deviation(xtal, bloch, data, hkl, position)[1]
    speed = np.abs(g[:, 1]) * abs(data.step)  # change of s in a frame
    half = np.radians(MARGIN) / abs(data.step) \
        + 2 * np.pi * WIDTH / np.maximum(speed, 1e-9)
    half = np.ceil(np.minimum(half, LONGEST)).astype(int)
    middle = np.round(position).astype(int)
    keep = (np.abs(g[:, 1]) > cred.SLOWEST * np.linalg.norm(g[:, :2], axis=1)) \
        & (middle - half >= 0) & (middle + half < number)
    return hkl[keep], position[keep], half[keep]


def background(boxes, ring, away):
    """
    The background of each spot, a parabola in the distance from the direct beam
    (away, pixels), because the diffuse scattering around the direct beam is
    steep.  Pixels that are much too bright belong to other spots.
    boxes, ring (True for the pixels to use), away : [n, size, size]
    Returns coefficients [n, 3], the variance and the number of pixels.
    """
    n = len(boxes)
    y, use = boxes.reshape(n, -1), ring.reshape(n, -1).copy()
    x = away.reshape(n, -1) / 5
    powers = np.stack((np.ones_like(x), x, x**2))  # [3, n, pixels]
    for k in range(5):
        w = powers * use
        matrix = np.einsum('inp,jnp->nij', w, powers) + 1e-6 * np.eye(3)
        c = np.linalg.solve(matrix, np.einsum('inp,np->ni', w, y)[..., None])[..., 0]
        level = np.einsum('ni,inp->np', c, powers)
        number = np.maximum(use.sum(axis=1), 1)
        variance = np.sum(use * (y - level)**2, axis=1) / np.maximum(number - 3, 1)
        if k < 4:
            # the median is not affected by a few bright pixels
            size = np.array([np.median(a[b]) if b.any() else 0 for a, b in
                             zip(np.abs(y - level), use)]) * 1.483
            limit = 3 * np.maximum(size, np.sqrt(np.maximum(level.mean(axis=1), 0)
                                                 + 0.1))
            use &= y - level < limit[:, None]
    return c, variance, number


def integrate(xtal, bloch, data, frames, geometry, hkl, frame, radii, ring):
    """
    Counts above the background of reflections hkl [n, 3], each in one frame [n],
    inside circles of these radii (pixels).  Returns counts [n, n_radii], their
    variances for one electron = one count, the variance and the level of the
    background, and the largest pixel.  nan outside the detector and next to
    the direct beam.
    ring : inner radius of the background
    """
    position = geometry(cred.deviation(xtal, bloch, data, hkl, frame)[1], frame)
    centre = geometry.centre(frame)
    radii = np.atleast_1d(radii)
    result = np.full((len(frame), 2 * len(radii) + 3), np.nan)
    grid_y, grid_x = np.mgrid[-HALF:HALF+1, -HALF:HALF+1]
    order = np.argsort(frame, kind='stable')
    limits = np.searchsorted(frame[order], np.arange(len(frames) + 1))
    height, width = frames.shape

    def one(f):
        rows = order[limits[f]:limits[f+1]]
        middle = np.round(position[rows]).astype(int)
        ok = np.all((middle >= HALF) & (middle < np.array([width, height]) - HALF),
                    axis=1)
        # the direct beam must not be in this area
        ok &= np.linalg.norm(position[rows] - centre[rows], axis=1) > HALF
        rows, middle = rows[ok], middle[ok]
        if len(rows) == 0:
            return
        x = middle[:, 0, None, None] + grid_x
        y = middle[:, 1, None, None] + grid_y
        boxes = frames[f][y, x].astype(float)
        dx = x - position[rows, 0, None, None]
        dy = y - position[rows, 1, None, None]
        distance = np.hypot(dx, dy)
        away = np.hypot(x - centre[rows, 0, None, None],
                        y - centre[rows, 1, None, None]) \
            - np.linalg.norm(position[rows] - centre[rows], axis=1)[:, None, None]
        use = (distance > ring) & (distance < HALF - 0.5) & (np.abs(away) < 5)
        c, variance, number = background(boxes, use, away)
        level = np.maximum(c[:, 0, None, None] + c[:, 1, None, None] * away / 5
                           + c[:, 2, None, None] * (away / 5)**2, 0)
        # the part of each pixel that is inside
        fine = np.stack([np.hypot(dx + a, dy + b) for a in SUB for b in SUB])
        for k, r in enumerate(radii):
            inside = (fine < r).mean(axis=0)
            area = inside.sum(axis=(1, 2))
            result[rows, 2*k] = (inside * (boxes - level)).sum(axis=(1, 2))
            result[rows, 2*k+1] = (inside**2 * np.maximum(boxes, level)).sum(
                axis=(1, 2)) + area**2 * np.maximum(c[:, 0], 0) / number
        result[rows, -3], result[rows, -2] = variance, np.maximum(c[:, 0], 0)
        result[rows, -1] = boxes.max(axis=(1, 2), where=distance < radii.max(),
                                     initial=0)

    each(one, range(len(frames)))
    return result[:, 0:-3:2], result[:, 1:-3:2], result[:, -3], result[:, -2], \
        result[:, -1]


def neighbours(position, frame, counts):
    """
    The counts of all other reflections that are in the area around each one,
    in the same frame.  position [n, 2], pixels
    """
    result = np.zeros(len(frame))
    order = np.argsort(frame, kind='stable')
    steps = np.flatnonzero(np.diff(frame[order])) + 1
    for rows in np.split(order, steps):
        distance = np.linalg.norm(position[rows, None] - position[rows], axis=2)
        result[rows] = ((distance < HALF) & (distance > 0.5)) \
            @ np.nan_to_num(np.maximum(counts[rows], 0))
    return result


def find_radius(xtal, bloch, data, frames, geometry, largest):
    """
    The radius of the spots, from strong ones: 93% of the counts inside the
    largest circle, which must not touch the next reflection.  A circle that is
    too small loses a different part of each spot.
    """
    strong = np.argsort(-data.total(data.counts))[:300]
    frame = np.clip(np.round(data.centre[strong]).astype(int), 0, len(frames) - 1)
    radii = np.append(np.arange(1, largest, 0.5), largest)
    counts = integrate(xtal, bloch, data, frames, geometry, data.hkl[strong],
                       frame, radii, largest + GAP)[0]
    ok = np.isfinite(counts[:, 0]) & (counts[:, -1] > 0)
    part = np.median(counts[ok] / counts[ok, -1:], axis=0)
    radius = float(np.interp(0.93, np.maximum.accumulate(part), radii))
    print("  Part of the counts inside a radius (pixels): " + ", ".join(
        f"{r:g}: {100*p:.0f}%" for r, p in zip(radii, part)))
    return radius


def write_profiles(path, curves):
    """
    Rocking curves in the format of PETS, so that they can be used again as
    cred_profiles.  curves : list of (indices, columns frame, counts, sigma)
    """
    with open(path, 'w', encoding='utf-8') as file:
        for n, (hkl, rows) in enumerate(curves):
            file.write(f"# {n+1:5d}\n")
            for frame, counts, sigma in rows:
                file.write("".join(f"{x:4d}" for x in hkl)
                           + f"{'':42s}{counts:16.4f}{sigma:14.4f}{0:12.4f}"
                           f"{int(frame)+1:4d}\n")
            file.write("\n\n")


def run(xtal, bloch, rc, data, folder, path):
    """
    Replaces the rocking curves in data (those of PETS, used for a start) with
    curves that are measured in the frames.  path : where to write them.
    """
    frames = Frames(rc.cred_frames if os.path.isabs(rc.cred_frames)
                    else os.path.join(folder, rc.cred_frames))
    print(f"Integration of {len(frames)} frames, {frames.shape[1]} x "
          f"{frames.shape[0]} pixels")
    if len(frames) != len(data.angle):
        raise ValueError(f"There are {len(frames)} frames, but {len(data.angle)} "
                         f"in {rc.cred_file}")
    turn = np.copy(data.turn)
    if len(data.hkl) >= 12:
        cred.refine_orientation(xtal, bloch, data, rc.orientation_window)
    geometry = find_geometry(xtal, bloch, rc, data, frames)

    # half the distance between neighbours on the detector
    n = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing='ij'),
                 axis=-1).reshape(-1, 3)
    pure = np.all(np.abs(xtal.symmetry_matrix - np.eye(3)) < 1e-6, axis=(1, 2))
    phase = n @ xtal.symmetry_vector[pure].T
    n = n[np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1) & n.any(axis=1)]
    shortest = np.linalg.norm(n @ xtal.t_mat_cr2or.T, axis=1).min() / (2 * np.pi)
    largest = float(np.clip(shortest / rc.pixel_size / 2, 1.5, HALF - GAP - 4))
    radius = rc.spot_radius or find_radius(xtal, bloch, data, frames, geometry,
                                           largest)
    if radius > largest + 0.1:
        rc.warnings.append(f"Spots with spot_radius = {radius:g} overlap, the "
                           f"distance between them is {2*largest:.1f} pixels")
        print("  ***" + rc.warnings[-1] + "***")
    limit = rc.cred_resolution or 1.001 * np.linalg.norm(
        data.hkl @ xtal.t_mat_cr2or.T, axis=1).max() / (2 * np.pi)

    for cycle in range(2):
        hkl, position, half = predict(xtal, bloch, data, limit)
        number = 2 * half + 1
        first = np.append(0, np.cumsum(number))
        which = np.repeat(np.arange(len(hkl)), number)
        frame = np.round(position).astype(int)[which] - half[which] \
            + np.arange(first[-1]) - first[which]
        counts, variance, spread, level, top = integrate(
            xtal, bloch, data, frames, geometry, hkl[which], frame, radius,
            radius + GAP)
        counts, variance = counts[:, 0], variance[:, 0]
        # counts for one electron, from the background
        useful = np.isfinite(level) & (level > 0.5)
        gain = float(np.median(spread[useful] / level[useful])) \
            if useful.sum() > 100 else 1.0
        gain = max(gain, 1.0)
        # weak spots contain a small part of strong ones next to them
        other = TAIL * neighbours(geometry(cred.deviation(
            xtal, bloch, data, hkl[which], frame)[1], frame), frame, counts)
        error = np.sqrt(gain * variance + 1 + other**2)
        total = np.add.reduceat(counts, first[:-1])
        # this part has the same sign in all frames
        sigma = np.sqrt(np.add.reduceat(error**2, first[:-1])
                        + np.add.reduceat(other, first[:-1])**2)
        good = np.isfinite(total)
        strong = good & (total > max(rc.cred_signal, 0 if cycle else 10) * sigma)
        curves = [(hkl[i], np.column_stack((frame[k], counts[k], error[k])))
                  for i in np.flatnonzero(strong)
                  for k in [slice(first[i], first[i+1])]]
        if len(curves) < 5:
            raise ValueError("Too few reflections were found in the frames")
        cred.set_rows(data, curves)
        data.centre = np.array([cred.bragg_position(c[:, 0], c[:, 1])
                                for _, c in curves])
        # a noisy or wrong curve can have its maximum anywhere
        near = np.abs(data.centre - position[strong]) < (
            6 if cycle == 0 else np.maximum(3, half[strong] / 2))
        lost = int(np.sum(~near))
        data.select(near)
        if cycle == 0:
            cred.refine_orientation(xtal, bloch, data, rc.orientation_window)
    rows = [slice(data.first[i], data.first[i+1]) for i in range(len(data.hkl))]
    print(f"  Spot radius {radius:.2f} pixels, {gain:.2f} counts for each electron "
          "(from the background)")
    print(f"  {len(hkl)} reflections with |g| < {limit:.2f} 1/Å cross the Ewald "
          f"sphere, {good.sum()} on the detector")
    print(f"  {strong.sum()} are stronger than {rc.cred_signal:g} sigma, {lost} of "
          f"them not used because their maximum is in the wrong place")
    full = top[np.isfinite(top)].max()
    if (top == full).sum() > 5:
        rc.warnings.append(f"{(top == full).sum()} spots have a pixel with the same "
                           f"largest value, {full:g}. Is the detector saturated?")
        print("  ***" + rc.warnings[-1] + "***")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_profiles(path, [(data.hkl[i], np.column_stack((
        data.frame[k], data.counts[k], data.error[k]))) for i, k in
        enumerate(rows)])
    print(f"  Rocking curves: {path}")
    data.turn, data.blocks = turn, None
    return geometry, radius
