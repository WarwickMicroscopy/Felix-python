# -*- coding: utf-8 -*-
"""
Figures for publication, 180 mm wide (two columns), as .pdf with text that can
be edited and as .png with 600 dots per inch.

- *_patterns: the measured patterns, where they are in the diffraction pattern
- *_fit: experiment, refined simulation and difference for every pattern that
  is different by symmetry

Patterns without their centre, where the Bragg condition is met, are left out.
write_figures is called at the end by felixrefine.py.
"""
import os
import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from pylix_modules import pylix as px
from pylix_modules import simulate as sim

INK, GREY = '#191919', '#666666'
STYLE = {'pdf.fonttype': 42, 'font.family': 'sans-serif', 'font.size': 7,
         'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
         'mathtext.fontset': 'custom', 'mathtext.rm': 'sans'}
WIDTH = 180 / 25.4  # inches
RESOLUTION = 600
ACROSS = 8  # most patterns next to each other in *_fit
OUTLINE = [withStroke(linewidth=1.2, foreground='#191919')]
difference = LinearSegmentedColormap.from_list(
    'difference', ['#0f4a96', '#6aabf1', '#ffffff', '#f08c8c', '#a81f20'])


def index_label(g):
    """indices with a bar for a minus sign"""
    space = r"\ " if max(abs(int(x)) for x in g) > 9 else ""
    return r"$\mathrm{" + space.join(
        rf"\bar{{{-x}}}" if x < 0 else str(x) for x in map(int, g)) + "}$"


def with_centre(bloch, cbed, rc):
    """which patterns have data at their centre, k = -g/2"""
    n = len(cbed.valid)
    edge = 2 * np.pi * rc.convergence_angle
    g = bloch.g_pool[bloch.hkl_output]
    keep = np.zeros(len(g), dtype=bool)
    for j, (up, right, along) in enumerate(g):
        size = up**2 + right**2
        if size < 1e-6:
            keep[j] = cbed.weight[j] > 0
            continue
        # the point of the line where the Bragg condition is met that is
        # closest to the zone axis, also for higher order Laue zones
        t = -0.5 - (0.5 * along**2 + bloch.big_k_mag * along) / size
        row, column = (1 - t * up / edge) / 2 * n, (1 + t * right / edge) / 2 * n
        if 0 <= row < n and 0 <= column < n:
            keep[j] = cbed.valid[int(row), int(column), j] and cbed.weight[j] > 0
    return keep


def families(here, chosen):
    """
    Groups of patterns that are the same by symmetry: by operations that keep
    the direction of the beam, or reverse it if there are only reflections of
    the zero order Laue zone.  The best of each comes first.
    """
    xtal, bloch, cbed, rc = here[0], here[4], here[5], here[6]
    hkl = bloch.hkl_indices[bloch.hkl_output]
    beam = np.asarray(rc.incident_beam_direction, float)
    flat = np.abs(bloch.g_pool[bloch.hkl_output][:, 2]).max() < 1e-3
    turned = [m for m in xtal.symmetry_matrix if np.allclose(m @ beam, beam)
              or flat and np.allclose(m @ beam, -beam)]
    length = np.linalg.norm(bloch.g_pool[bloch.hkl_output], axis=1).round(4)
    full = cbed.valid.mean(axis=(0, 1))
    left, groups = list(chosen), []
    while left:
        first = left[0]
        same = {tuple(np.round(hkl[first] @ m).astype(int)) for m in turned}
        group = [j for j in left if tuple(hkl[j]) in same or j == first]
        left = [j for j in left if j not in group]
        # most data first, then positive indices
        group.sort(key=lambda j: (-round(full[j], 1), (hkl[j] < 0).sum(),
                                  *(-hkl[j])))
        groups.append(group)
    groups.sort(key=lambda s: (length[s[0]], *(-hkl[s[0]])))
    return groups


def without_margin(cbed):
    """the part of the patterns that has data, the same on all sides"""
    n, some = len(cbed.valid), cbed.valid.any(axis=2)
    lines = np.flatnonzero(some.any(axis=1)), np.flatnonzero(some.any(axis=0))
    m = min(min(x[0], n - 1 - x[-1]) for x in lines)
    return slice(m, n - m)


def angle(cbed, rc):
    """range of incident beam directions in the figures, mrad"""
    part = without_margin(cbed)
    return 2000 * rc.convergence_angle * (part.stop - part.start) \
        / len(cbed.valid) * px.electron_wavelength(rc.accelerating_voltage_kv)


def scale_bar(ax, width):
    """angle of the incident beam, at the bottom left; width is in mrad"""
    bar = max((b for b in (1, 2, 5, 10, 20, 50, 100) if b < 0.5 * width),
              default=width / 2)
    ax.plot([0.07, 0.07 + bar / width], [0.08] * 2, color='white', linewidth=1.5,
            path_effects=[withStroke(linewidth=2.5, foreground=INK)],
            transform=ax.transAxes, solid_capstyle='butt')
    ax.text(0.07, 0.11, f"{bar:g} mrad", transform=ax.transAxes, size=5.5,
            color='white', va='bottom', path_effects=OUTLINE)


def bare(ax):
    """no ticks, a thin grey frame"""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color('#bbbbbb')
        side.set_linewidth(0.4)


def fraction_of_beam(cbed, rc, compare=False):
    """
    Experiment and fit as fractions of the incident beam, [n, n, n_out].  The
    level of each pattern is that of the simulation.  To compare them, this is
    the smooth background that is free in the refinement (rc.background_order).
    """
    expt, fit = np.array(cbed.lacbed_expt, float), cbed.lacbed_fit
    common = sim.one_scale(cbed, fit) if rc.common_scale else None
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        a, b = expt[:, :, j][ok], fit[:, :, j][ok]
        p, q = (sim.without_background(cbed, v, j) for v in (a, b))
        slope = common or max(p @ q / (q @ q + 1e-30), 1e-30)
        if compare:
            expt[:, :, j][ok] = b + p / slope - q
        else:
            expt[:, :, j] = (expt[:, :, j] - a.mean()) / slope + b.mean()
    return np.where(cbed.valid, expt, np.nan), \
        np.where(cbed.valid, fit, np.nan)


def measured_patterns(here):
    """all measured patterns, at the positions of their reflections"""
    bloch, cbed, rc = here[4:]
    chosen = np.flatnonzero(with_centre(bloch, cbed, rc))
    if not len(chosen):
        return None
    g = bloch.g_pool[bloch.hkl_output][chosen][:, :2]
    place = np.column_stack((g[:, 1], g[:, 0]))  # right, up
    # as large as possible without covering each other
    apart = np.abs(place[:, None] - place[None]).max(axis=-1)
    apart = apart[apart > 1e-6]
    place = place / (apart.min() if len(apart) else 1.0) * 1.03
    low, high = place.min(axis=0) - 0.5, place.max(axis=0) + 0.5
    size = high - low
    bar = 0.35  # inches, for the scale
    inch = min(WIDTH / size[0], 8.6 / size[1])
    height = size[1] * inch + bar
    fig = Figure(figsize=(WIDTH, height))
    image, _ = fraction_of_beam(cbed, rc)
    part = without_margin(cbed)
    image = 100 * np.clip(image[part, part], 0, None)
    top = np.nanpercentile(image[:, :, chosen], 99.8)
    left = (WIDTH - size[0] * inch) / 2
    norm = PowerNorm(0.5, 0, top)
    first = chosen[np.argmin(np.abs(g).sum(axis=1))]
    for j, p in zip(chosen, place):
        x, y = (p - 0.5 - low) * inch
        ax = fig.add_axes([(left + x) / WIDTH, (bar + y) / height,
                           inch / WIDTH, inch / height])
        shown = ax.imshow(image[:, :, j], cmap='gray', norm=norm)
        ax.set_facecolor('#555555')
        bare(ax)
        ax.text(0.95, 0.93, index_label(bloch.hkl_indices[bloch.hkl_output[j]]),
                transform=ax.transAxes, size=min(7, 9 * inch), color='white',
                ha='right', va='top', path_effects=OUTLINE)
        if j == first:
            scale_bar(ax, angle(cbed, rc))
    axis = fig.add_axes([0.3, 0.22 / height, 0.4, 0.07 / height])
    ticks = [0] + [x for x in (.01, .1, .5, 2, 5, 10, 20, 40, 60, 80, 100)
                   if 0.01 * top < x < top]
    bar = fig.colorbar(shown, cax=axis, orientation='horizontal', ticks=ticks,
                       format='%g')
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(labelsize=6, colors=GREY, length=2, width=0.4, pad=1)
    fig.text(0.71, 0.255 / height, "% of the incident beam", size=6, color=GREY,
             va='center')
    return fig


def comparison(here):
    """experiment, simulation and difference, one pattern of each family"""
    bloch, cbed, rc = here[4:]
    chosen = np.flatnonzero(with_centre(bloch, cbed, rc))
    if not len(chosen):
        return None
    groups = families(here, chosen)
    part = without_margin(cbed)
    expt, fit = (x[part, part] for x in fraction_of_beam(cbed, rc, True))
    foms = 100 * rc.fom_array[rc.best_t]
    blocks = int(np.ceil(len(groups) / ACROSS))
    gap, head, left = 0.03, 0.17, 0.17  # inches
    across = max(int(np.ceil(len(groups) / blocks)), 5)
    side = (WIDTH - left - gap * (across - 1)) / across
    block = head + 3 * side + 2 * gap + 0.30
    height = blocks * block
    fig = Figure(figsize=(WIDTH, height))
    for k, group in enumerate(groups):
        row, column = divmod(k, across)
        j, top = group[0], height - row * block - head
        x = left + column * (side + gap)
        low, high = 100 * np.nanpercentile(fit[:, :, j], (0.5, 99.7))
        most = max((high - low) / 5, 1e-6)
        images = ((expt, dict(cmap='gray', vmin=low, vmax=high)),
                  (fit, dict(cmap='gray', vmin=low, vmax=high)),
                  (expt - fit, dict(cmap=difference, vmin=-most, vmax=most)))
        for m, (image, style) in enumerate(images):
            y = top - side - m * (side + gap)
            ax = fig.add_axes([x / WIDTH, y / height, side / WIDTH, side / height])
            ax.imshow(100 * image[:, :, j], **style)
            bare(ax)
            if m == 0 and k == 0:
                scale_bar(ax, angle(cbed, rc))
            if column == 0:
                fig.text(0.07 / WIDTH, (y + side / 2) / height,
                         ("experiment", "simulation", "difference")[m], size=7,
                         color=INK, rotation=90, ha='center', va='center')
        g = bloch.hkl_indices[bloch.hkl_output[j]]
        fig.text(x / WIDTH, (top + 0.035) / height, index_label(g), size=7.5,
                 color=INK, va='bottom')
        fig.text((x + side) / WIDTH, (top + 0.035) / height, f"{foms[j]:.2f} %",
                 size=6, color=GREY, ha='right', va='bottom')
        fig.text((x + side / 2) / WIDTH, (y - 0.04) / height,
                 f"{abs(low) if abs(low) < 0.05 else low:.1f} to {high:.1f}\n"
                 f"difference \u00b1{most:.2g}",
                 size=5.5, color=GREY, ha='center', va='top', linespacing=1.25)
    return fig


CAPTIONS = {
    "patterns": (
        "D-LACBED patterns of {name}, beam direction {beam}, {kv:g} kV, each at "
        "the position of its reflection. Every pattern has the same range of "
        "incident beam directions, {width:.1f} mrad. Intensities are on a "
        "square-root scale{scaled}."),
    "fit": (
        "Experiment, refined simulation and difference for {name}, beam "
        "direction {beam}, thickness {t:.1f} nm. One pattern of each set that "
        "is equivalent by symmetry; the number on the right is its figure of "
        "merit, {merit:.2f} % on average. Numbers below are the grey scale and "
        "that of the difference, in % of the incident beam{scaled}; red: the "
        "experiment is brighter.{smooth}")}


def write_figures(here, folder=None, note=""):
    """
    The figures of one set of patterns, in the folder with the results or
    another one.  note is added to the captions.  Returns the names of the files
    """
    xtal, rc = here[0], here[6]
    name, results = sim.output_names(xtal, rc)
    folder = folder or results
    os.makedirs(folder, exist_ok=True)
    values = dict(
        name=xtal.chemical_formula, beam=px.vector_text(rc.incident_beam_direction),
        kv=rc.accelerating_voltage_kv, t=rc.refined_thickness / 10,
        merit=100 * rc.fom_array[rc.best_t] @ here[5].weight,
        width=angle(here[5], rc),
        scaled=" (one factor for all patterns, from the simulation)"
        if rc.common_scale else
        " (each pattern scaled separately to the simulation)",
        smooth=" A smooth background, free in each pattern in the "
        "refinement, was removed." if rc.background_order > 0 else "")
    done, captions = [], []
    with matplotlib.rc_context(STYLE):
        for kind, draw in (("patterns", measured_patterns), ("fit", comparison)):
            fig = draw(here)
            if fig is None:
                print("No figures: no pattern includes its centre")
                return done
            path = os.path.join(folder, f"{name}_{kind}")
            try:
                fig.savefig(path + ".pdf", dpi=RESOLUTION)
                fig.savefig(path + ".png", dpi=RESOLUTION)
            except PermissionError:
                print(f"***{path} is open in another program, not written***")
                continue
            done += [path + ".pdf", path + ".png"]
            captions.append(f"{name}_{kind}\n" + CAPTIONS[kind].format(**values)
                            + note)
    with open(os.path.join(folder, f"{name}_captions.txt"), "w",
              encoding="utf-8") as file:
        file.write("\n\n".join(captions) + "\n")
    print(f"Figures saved in {folder}")
    return done