# -*- coding: utf-8 -*-
"""
The report of a refinement, a .pdf with

- the result, its uncertainties, and warnings
- the stages of the refinement, and whether each one was an improvement
- progress, thickness, and the match of each pattern
- correlations between the variables
- the checks (see strategy.py)
- experiment, simulation and difference for every pattern
- the part of the patterns that determines each variable
- the settings that were used

write_report is called at the end by felixrefine.py.
"""
import os
import textwrap
import time
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter)
from pylix_modules import pylix as px
from pylix_modules import simulate as sim
from pylix_modules import strategy as st
from pylix_modules import potential as pot
from pylix_modules import cred

INK, GREY, LINE = '#191919', '#666666', '#d9d9d9'
BLUE, ORANGE, RED = '#257de0', '#f47230', '#dc3c3d'
blues = LinearSegmentedColormap.from_list(
    'blues', ['#eaf3fe', '#9dc8f7', '#338ced', '#1757ac', '#0e3d7e'])
diverging = LinearSegmentedColormap.from_list(
    'diverging', ['#0f4a96', '#6aabf1', '#efefef', '#f08c8c', '#a81f20'])
A4 = (8.27, 11.69)


class Pages:
    """text and tables that run from one page to the next"""

    def __init__(self, pdf):
        self.pdf, self.fig, self.y = pdf, None, 0.0
        self.prefix = ''  # of all titles, the number of the data set

    def new(self, title):
        self.close()
        self.title = title
        self.fig = Figure(figsize=A4)
        self.fig.text(0.08, 0.95, self.prefix + title, size=16, color=INK, weight='bold')
        self.y = 0.92

    def close(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.fig = None

    def space(self, height):
        """starts a new page if there is less than this, a fraction of a page"""
        if self.y - height < 0.05:
            title = self.title.removesuffix(', continued') + ', continued'
            self.new(title)

    def text(self, text, size=9, color=INK, weight='normal', gap=0.0):
        self.y -= gap
        for part in str(text).split('\n'):
            for line in textwrap.wrap(part, int(860 / size)) or ['']:
                self.space(0.02)
                self.fig.text(0.08, self.y, line, size=size, color=color,
                              weight=weight, va='top')
                self.y -= 0.00195 * size
        self.y -= 0.004

    def heading(self, text):
        self.space(0.10)
        self.text(text, 11, weight='bold', gap=0.012)

    def table(self, header, rows, widths, size=8):
        """widths are fractions of the page; numbers are on the right"""
        left = 0.08 + np.concatenate(([0], np.cumsum(widths)[:-1]))

        def line(items, y, **style):
            for k, item in enumerate(items):
                right = k > 0 and not isinstance(item, Left)
                self.fig.text(left[k] + (widths[k] - 0.012 if right else 0), y,
                              str(item), size=size, va='top',
                              ha='right' if right else 'left', **style)

        def head():
            line(header, self.y, color=GREY)
            self.y -= 0.0165
            self.rule()
        self.space(0.05)
        head()
        for row in rows:
            page = self.fig
            self.space(0.02)
            if self.fig is not page:
                head()
            line(row, self.y, color=INK)
            self.y -= 0.0155
        self.y -= 0.008

    def rule(self):
        ax = self.fig.add_axes([0.08, self.y + 0.002, 0.84, 0.0005])
        ax.axhline(0, color=LINE, linewidth=0.8)
        ax.axis('off')

    def axes(self, height, left=0.14, width=0.78, below=0.05):
        """a graph below the text so far"""
        self.space(height + below)
        self.y -= height
        ax = self.fig.add_axes([left, self.y, width, height])
        self.y -= below
        tidy(ax)
        return ax


class Left(str):
    """a word in a table that is on the left of its column"""


def tidy(ax):
    """thin grey axes"""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(LINE)
    ax.tick_params(labelsize=8, colors=GREY, length=3)
    ax.grid(True, color='#eeeeee', linewidth=0.6)
    ax.set_axisbelow(True)


def digits(sigma):
    """number of decimals for a value with this uncertainty"""
    return int(np.clip(1 - np.floor(np.log10(max(sigma, 1e-9))), 0, 6))


def number(value, sigma):
    """a value with the decimals that its uncertainty allows"""
    return f"{value:.{digits(sigma) if sigma > 0 else 4}f}"


def summary(page, here, seconds):
    """first page: structure, variables, warnings"""
    xtal, basis, cell, hkl, bloch, cbed, rc = here
    page.new(f"{xtal.chemical_formula}: refinement report")
    page.text(f"{time.strftime('%d %B %Y, %H:%M')}.  Felix {px.get_git()[:8]}.  "
              f"{seconds/60:.1f} minutes, {rc.iter_count} simulations.", 8, GREY)
    page.text(rc.path, 8, GREY)
    n_patterns = np.count_nonzero(cbed.weight)
    page.table(("Figure of merit, thickness", ""), [
        ("Figure of merit as refined, mean of all patterns",
         f"{100*rc.misfit_final:.3f} %"),
        ("The same with all pixels", f"{100*rc.best_fit:.3f} %"),
        ("Thickness", f"{rc.refined_thickness/10:.2f} +/- "
         f"{rc.thickness_sigma/10:.2f} nm"),
        ("Patterns", n_patterns),
        ("Space group", f"{xtal.space_group}, number {xtal.space_group_number}"),
        ("Beam direction, x direction", f"{px_vector(rc.incident_beam_direction)}, "
         f"{px_vector(rc.x_direction)}"),
        ("Remaining distortion", f"{np.linalg.norm(rc.best_distortion):.2f} pixels"
         if rc.best_distortion is not None else "none")], (0.45, 0.39))
    result_tables(page, here)


def result_tables(page, here):
    """the refined variables, the structure, and warnings"""
    xtal, basis, rc = here[0], here[1], here[6]
    page.heading("Refined variables")
    names, _ = st.variable_names(basis, rc)
    results = rc.check_results or []
    model = [r["change"] for r in results if r["kind"] in ("model", "beams")]
    rows = []
    for i, name in enumerate(names):
        s = rc.sigma_final[i]
        rows.append((i + 1, Left(name), number(rc.best_var_final[i], s),
                     number(s, s) if s > 0 else "-",
                     f"{100*rc.specific[i]:.0f} %" if rc.specific is not None else "-",
                     number(np.abs(model)[:, i].max() * s, s) if model else "-"))
    page.table(("", Left("variable"), "value", "uncertainty", "specific",
                "effect of model"), rows, (0.05, 0.25, 0.14, 0.14, 0.11, 0.15))
    page.text("Uncertainty: one standard deviation, from the scatter between "
              f"{'reflections' if rc.cred_file else 'patterns'}. It does not include errors of the model; 'effect of "
              "model' is the largest change found by the checks 'model' and "
              "'beams'. Specific: the part of the effect of a variable that "
              "can't be imitated by the others.", 8, GREY)

    page.heading("Structure")
    extra = rc.scatter_factor_method > 3
    b = px.equivalent_b(xtal, basis.u_aniso)
    rows = []
    for j in range(basis.n_atoms):
        r = basis.atom_position[j]
        row = [basis.atom_label[j], *(f"{x:.5f}" for x in r),
               f"{basis.occupancy[j]:.3f}", f"{b[j]:.3f}"]
        if extra:
            charge = basis.atomic_number[j] - basis.pc[j] - basis.pv[j]
            row += [f"{basis.pv[j]:.3f}", f"{basis.kappa[j]:.3f}",
                    f"{charge:+.2f}" if rc.charge_sigma is None else
                    px.with_uncertainty(charge, rc.charge_sigma[j], 2)]
        rows.append(row)
    page.table(("atom", "x", "y", "z", "occupancy", "B") +
               (("valence", "kappa", "charge") if extra else ()), rows,
               (0.08,) + (0.095,) * (8 if extra else 5))

    page.heading("Please look at")
    for text in rc.warnings or ["Nothing: no problems were found."]:
        page.text("-  " + text, 9)


def px_vector(v):
    """a vector of indices as text, [1 -1 0]"""
    return "[" + " ".join(f"{x:g}" for x in v) + "]"


def stages_page(page, here):
    """what each stage achieved, and the values after each"""
    rc = here[6]
    page.new("Stages")
    if rc.indexing:
        page.heading("Indices of the patterns")
        page.table(("indices", "figure of merit", "thickness", ""), [
            (r["name"], f"{100*r['misfit']:.2f} %", f"{r['thickness']/10:.0f} nm",
             "used" if r["used"] else "") for r in rc.indexing],
            (0.42, 0.16, 0.14, 0.1))
    rows = []
    for n, s in enumerate(rc.stages):
        rows.append((n + 1, Left(s.mode), Left(s.note), len(s.values),
                     f"{100*s.misfit:.3f} %", "" if s.gain is None else
                     f"{100*s.gain:.3f} +/- {100*s.gain_error:.3f} %",
                     "" if s.gain is None else
                     f"{s.better} of {np.count_nonzero(here[5].weight)}",
                     s.simulations, f"{s.seconds:.0f} s"))
    page.heading("Improvement")
    page.table(("", Left("mode"), Left(""), "variables", "figure of merit",
                "improvement", "patterns better", "simulations", "time"), rows,
               (0.03, 0.09, 0.11, 0.08, 0.12, 0.16, 0.13, 0.09, 0.06), 7.5)
    page.text("An improvement less than twice its uncertainty is not "
              "significant, unless nearly all patterns are better: the extra "
              "variables are then not needed.", 8, GREY)
    if len(rc.stages) > 1:
        keys, labels = [], {}
        for s in rc.stages:
            for key, label in zip(s.keys, s.labels):
                labels[key] = label
                keys += [] if key in keys else [key]
        rows = [["thickness (nm)"] + [f"{s.thickness/10:.1f}" for s in rc.stages]]
        for key in keys:
            row = [labels[key]]
            for s in rc.stages:
                k = s.keys.index(key) if key in s.keys else None
                row.append("" if k is None else
                           px.with_uncertainty(s.values[k], s.sigma[k], 4))
            rows.append(row)
        page.heading("Values after each stage")
        width = min(0.6 / len(rc.stages), 0.14)
        page.table(["variable"] + [f"{n+1}: {s.mode}" for n, s in
                                   enumerate(rc.stages)], rows,
                   [0.22] + [width] * len(rc.stages))
    page.space(0.32)
    page.heading("Figure of merit after each cycle")
    page.y -= 0.01
    ax = page.axes(0.17)
    start = 0
    for n, s in enumerate(rc.stages):
        x = np.arange(start, start + len(s.log))
        ax.plot(x, 100 * np.array(s.log), 'o-', color=BLUE, markersize=4,
                linewidth=1.5)
        if n:
            ax.axvline(start - 0.5, color=LINE, linewidth=0.8)
        ax.annotate(f"{n+1}: {s.mode}", (start - 0.4, 1.02), size=8, color=INK,
                    xycoords=('data', 'axes fraction'))
        start += len(s.log)
    logs = np.concatenate([s.log for s in rc.stages])
    if logs.max() > 5 * logs.min():
        ax.set_yscale('log')
        # 1, 2, 5, 10 rather than powers of ten
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("cycle", size=8, color=GREY)
    ax.set_ylabel("%", size=8, color=GREY)


def thickness_page(page, here):
    """figure of merit against thickness, all patterns and the average"""
    bloch, cbed, rc = here[4:]
    page.new("Figure of merit and thickness")
    for title, scan in (("Refined structure", rc.thickness_final),
                        ("First comparison, before the refinement",
                         rc.thickness_scan)):
        if scan is not None:
            page.heading(title)
            ax = page.axes(0.33, width=0.58, below=0.055)
            sim.draw_thickness(ax, bloch, cbed, scan, 0.4)


def pattern_scales(cbed):
    """scale of each pattern, experiment/simulation, relative to the mean"""
    scale = np.full(len(cbed.weight), np.nan)
    for j in np.flatnonzero(cbed.weight):
        ok = cbed.valid[:, :, j]
        scale[j] = np.polyfit(cbed.lacbed_fit[:, :, j][ok],
                              cbed.lacbed_expt[:, :, j][ok], 1)[0]
    return scale / sim.one_scale(cbed, cbed.lacbed_fit)


def patterns_page(page, here):
    """figure of merit and scale of each pattern, on the reciprocal lattice"""
    bloch, cbed, rc = here[4:]
    page.new("Match of each pattern")
    g = bloch.g_pool[bloch.hkl_output] / (2 * np.pi)
    foms = 100 * rc.fom_array[rc.best_t]
    used = cbed.weight > 0
    scale = pattern_scales(cbed)
    spread = max(np.nanmax(np.abs(scale - 1)), 0.05)
    for k, (title, value, colours, limits_) in enumerate((
            ("Figure of merit, %", foms, blues, (0, foms[used].max())),
            ("Intensity, experiment/simulation", scale, diverging,
             (1 - spread, 1 + spread)))):
        ax = page.fig.add_axes([0.08 + 0.45 * k, 0.55, 0.38, 0.34])
        # x is up and y to the right, as in the patterns
        dots = ax.scatter(g[used, 1], g[used, 0], c=value[used], s=110,
                          cmap=colours, vmin=limits_[0], vmax=limits_[1],
                          edgecolors=GREY, linewidths=0.5)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title(title, size=9, color=INK, loc='left')
        tidy(ax)
        ax.set_xlabel("1/\u00c5", size=8, color=GREY)
        bar = page.fig.colorbar(dots, ax=ax, orientation='horizontal',
                                fraction=0.04, pad=0.12)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8, colors=GREY)
    page.y = 0.5
    order = [j for j in np.argsort(-foms) if used[j]]
    indices = bloch.hkl_indices[bloch.hkl_output]
    page.heading("Worst first")
    half = (len(order) + 1) // 2
    cells = [(" ".join(map(str, indices[j])), f"{foms[j]:.2f}",
              f"{scale[j]:.2f}", f"{100*cbed.weight[j]:.1f}") for j in order]
    cells += [("",) * 4] * (2 * half - len(order))
    page.table((Left("h k l"), "merit, %", "intensity", "weight, %",
                Left("    h k l"), "merit, %", "intensity", "weight, %"),
               [a + (Left(4*" " + b[0]),) + b[1:] for a, b in
                zip(cells[:half], cells[half:])],
               (0.11, 0.09, 0.09, 0.09, 0.15, 0.09, 0.09, 0.09), 7.5)
    page.text("Intensity: scale of the experiment divided by that of the "
              "simulation. With one scale for all patterns (common_scale = 1) "
              "values far from 1 show a wrong structure factor; without it "
              "they are ignored in the refinement.", 8, GREY)


def matrix_picture(ax, values, columns, rows, limit, text):
    """a table coloured by value, with numbers if there is space"""
    ax.imshow(values, cmap=diverging, vmin=-limit, vmax=limit, aspect='auto')
    ax.grid(False)
    ax.set_xticks(range(len(columns)), columns, rotation=90)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(labelsize=7, colors=INK, length=0)
    for (i, j), x in np.ndenumerate(values):
        if len(columns) > 25:
            break
        ax.text(j, i, text.format(x), ha='center', va='center', size=6.5,
                color='white' if abs(x) > 0.65 * limit else INK)
    for side in ax.spines.values():
        side.set_visible(False)


def correlation_page(page, here):
    """correlations between the variables"""
    rc = here[6]
    names, _ = st.variable_names(here[1], rc)
    page.new("Correlations between the variables")
    n = len(names)
    if n > 25:  # a picture without numbers
        ax = page.fig.add_axes([0.2, 0.32, 0.72, 0.51])
        ax.imshow(rc.correlation, cmap=diverging, vmin=-1, vmax=1)
        ax.set_xticks(range(n), names, rotation=90)
        ax.set_yticks(range(n), names)
        ax.tick_params(labelsize=min(7, 280 / n), length=0)
        return
    height = min(0.03 * n + 0.05, 0.6)
    page.y -= height
    ax = page.fig.add_axes([0.24, page.y, 0.68, height])
    matrix_picture(ax, rc.correlation, names, names, 1.0, "{:.2f}")
    page.y -= 0.17
    pairs = [(abs(rc.correlation[i, j]), i, j) for i in range(n)
             for j in range(i) if abs(rc.correlation[i, j]) > 0.9]
    if pairs:
        page.text("Pairs above 0.9 can hardly be told apart: only a combination "
                  "of the two is well determined.", 9)
        for _, i, j in sorted(pairs, reverse=True):
            page.text(f"{names[i]} and {names[j]}: {rc.correlation[i, j]:.2f}", 9)


def checks_page(page, here):
    """results of the checks"""
    rc = here[6]
    names, _ = st.variable_names(here[1], rc)
    page.new("Checks")
    for kind in dict.fromkeys(r["kind"] for r in rc.check_results):
        page.text(f"{kind}: {' '.join(st.CHECKS[kind].__doc__.split())}", 8)
    rows = rc.check_results
    page.table(("check", "figure of merit", "worse by", "thickness"), [
        (r["name"], f"{100*r['misfit']:.3f} %",
         f"{100*r['worse']:+.3f} +/- {100*r['error']:.3f} %",
         f"{r['thickness']/10:.2f} nm") for r in rows], (0.38, 0.15, 0.2, 0.11))
    page.text("Changes of the variables, in units of their uncertainty", 10,
              weight='bold', gap=0.01)
    others = [r for r in rows if r["kind"] != "profile"]
    if others:
        height = 0.022 * len(others)
        page.space(height + 0.16)
        page.y -= height
        ax = page.fig.add_axes([0.32, page.y, 0.60, height])
        matrix_picture(ax, np.array([r["change"] for r in others]), names,
                       [r["name"] for r in others], 3.0, "{:+.1f}")
        page.y -= 0.17
    profiles = [r for r in rows if r["kind"] == "profile"]
    for name in dict.fromkeys(r["name"].split(" = ")[0] for r in profiles):
        points = [(float(r["name"].split(" = ")[1]), r["worse"], r["error"])
                  for r in profiles if r["name"].startswith(name + " = ")]
        i = names.index(name)
        points = np.array(sorted(points + [(rc.best_var_final[i], 0.0, 0.0)]))
        page.space(0.27)
        page.text(f"{name}: change of the figure of merit when it is kept at "
                  "other values and the rest is refined", 9, GREY)
        ax = page.axes(0.18)
        ax.errorbar(points[:, 0], 100 * points[:, 1], 100 * points[:, 2],
                    fmt='o-', color=BLUE, markersize=5, linewidth=1.5,
                    elinewidth=1)
        ax.set_xlabel(name, size=8, color=GREY)
        ax.set_ylabel("%", size=8, color=GREY)


def compare_pages(pdf, here):
    """experiment, simulation and difference of all patterns"""
    bloch, cbed, rc = here[4:]
    used = np.flatnonzero(cbed.weight)
    foms = rc.fom_array[rc.best_t]
    per_page, across = 16, 2
    for first in range(0, len(used), per_page):
        fig = Figure(figsize=A4)
        fig.text(0.06, 0.96, rc.set_name + "Experiment, simulation, difference", size=16,
                 weight='bold', color=INK)
        fig.text(0.06, 0.945, "The first two on the same scale. Difference: "
                 "+/- one standard deviation of the pattern, red = experiment "
                 "is brighter", size=8, color=GREY)
        for k, j in enumerate(used[first:first + per_page]):
            row, column = divmod(k, across)
            ok = cbed.valid[:, :, j]
            a, b = cbed.lacbed_expt[:, :, j], cbed.lacbed_fit[:, :, j]
            slope, offset = np.polyfit(b[ok], a[ok], 1)
            low, high = np.percentile(a[ok], (0.5, 99.5))
            g = "".join(f" {x}" for x in bloch.hkl_indices[bloch.hkl_output[j]])
            fig.text(0.06 + 0.46 * column, 0.93 - 0.113 * row,
                     f"{g}   {100*foms[j]:.2f} %", size=7.5, color=INK, va='top')
            for m, (image, style) in enumerate((
                    (np.where(a == 0, low, a), dict(cmap='gray', vmin=low, vmax=high)),
                    (slope * b + offset, dict(cmap='gray', vmin=low, vmax=high)),
                    (cbed.lacbed_diff[:, :, j], dict(cmap=diverging, vmin=-1, vmax=1)))):
                ax = fig.add_axes([0.06 + 0.46 * column + 0.143 * m,
                                   0.82 - 0.113 * row, 0.138, 0.0976])
                ax.imshow(image, **style)
                ax.axis('off')
        pdf.savefig(fig, dpi=150)


def specific_pages(pdf, here):
    """for each variable, the patterns that say most about it"""
    bloch, cbed, rc = here[4:]
    names, _ = st.variable_names(here[1], rc)
    per_page, across = 9, 6
    mine = [i for i in range(len(names)) if rc.applies(i)]
    for first in range(0, len(mine), per_page):
        fig = Figure(figsize=A4)
        fig.text(0.06, 0.96, rc.set_name + "Where the information is", size=16,
                 weight='bold', color=INK)
        fig.text(0.06, 0.945, "The change of the patterns that is specific to "
                 "each variable, in the patterns where it is largest", size=8,
                 color=GREY)
        for row, i in enumerate(mine[first:first + per_page]):
            weight = np.sqrt(np.sum(cbed.lacbed_sig[i]**2, axis=(0, 1)))
            y = 0.925 - 0.1 * row
            fig.text(0.06, y, f"{names[i]}: {100*rc.specific[i]:.0f} % specific",
                     size=8, color=INK, va='top')
            for k, j in enumerate(np.argsort(-weight * (cbed.weight > 0))[:across]):
                image = cbed.lacbed_sig[i, :, :, j]
                size = np.percentile(np.abs(image), 99.5) + 1e-30
                ax = fig.add_axes([0.06 + 0.15 * k, y - 0.092, 0.11, 0.0778])
                ax.imshow(image, cmap=diverging, vmin=-size, vmax=size)
                ax.axis('off')
                g = " ".join(map(str, bloch.hkl_indices[bloch.hkl_output[j]]))
                ax.text(0.03, 0.03, g, transform=ax.transAxes, size=6.5,
                        color=INK, bbox=dict(facecolor='white', alpha=0.8,
                                             pad=1, linewidth=0))
        pdf.savefig(fig, dpi=150)


def structure_factor_page(page, here):
    """refined structure factors, compared with the model and neutral atoms"""
    rows = pot.compare(here)
    page.new("Structure factors")
    page.text("Fourier coefficients of the potential, in volts, with thermal "
              "vibration and without absorption. Model: the structure on the first "
              "page. Neutral: the same with neutral, spherical atoms. Phases of 0 or "
              "180 degrees are fixed by symmetry.", 8, GREY)
    page.table(
        (Left("h k l"), "g, 1/\u00c5", "|V|", "+/-", "model", "neutral",
         "change/+/-", "phase", "+/-", "change"),
        [(" ".join(map(str, r["hkl"])), f"{r['g']:.3f}",
          number(r["amplitude"], r["sigma"]), number(r["sigma"], r["sigma"]),
          number(r["model"], r["sigma"]), number(r["neutral"], r["sigma"]),
          f"{(r['amplitude'] - r['model']) / max(r['sigma'], 1e-9):+.1f}",
          f"{r['phase']:.1f}", "fixed" if r["fixed_phase"] else
          f"{r['phase_sigma']:.1f}", "" if r["fixed_phase"] else
          f"{r['phase_change']:+.1f}") for r in rows],
        (0.12, 0.08, 0.09, 0.08, 0.09, 0.09, 0.1, 0.08, 0.07, 0.08))
    page.space(0.3)
    page.heading("Difference from neutral atoms")
    page.text("Blue: refined. Grey: the model. Error bars are one standard "
              "deviation.", 8, GREY)
    ax = page.axes(0.18)
    g = np.array([r["g"] for r in rows])
    ax.axhline(0, color=LINE, linewidth=0.8)
    ax.plot(g, [r["model"] - r["neutral"] for r in rows], 's', color=GREY,
            markersize=4)
    ax.errorbar(g, [r["amplitude"] - r["neutral"] for r in rows],
                [r["sigma"] for r in rows], fmt='o', color=BLUE, markersize=4,
                elinewidth=1)
    ax.set_xlabel("g, 1/\u00c5", size=8, color=GREY)
    ax.set_ylabel("change of |V|, volts", size=8, color=GREY)


def potential_pages(pdf, here):
    """maps of the potential along the beam, and of the electron density"""
    xtal, basis, cell, rc = here[0], here[1], here[2], here[6]
    rows = pot.compare(here)
    hkl, refined, model, neutral = pot.all_reflections(here, rows)
    vectors = np.array([xtal.a_vec_m, xtal.b_vec_m, xtal.c_vec_m])[:, :2]
    height, width = np.clip(1.15 * np.abs(vectors).max(axis=0), 5, 14) / 2
    x, y = np.meshgrid(np.linspace(-height, height, 160),
                       np.linspace(-width, width, 160), indexing='ij')
    # atoms in this area: x is up, y to the right
    shifts = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3), -1).reshape(-1, 3)
    atoms = [(p, basis.atom_name[i]) for r, i in
             zip(cell.atom_coordinate, cell.basis_atom_index)
             for p in {tuple(np.round(r[:2] + s, 2)) for s in shifts @ vectors}
             if abs(p[0]) < height and abs(p[1]) < width]
    names = list(dict.fromkeys(a[1] for a in atoms))
    for density, title, unit in (
            (False, "Potential", "volts"),
            (True, "Electron density", "electrons/\u00c5\u00b3")):
        change = [refined - model, refined - neutral, model - neutral]
        if density:
            change = [pot.electron_density(xtal, hkl, v) for v in change]
        maps = [pot.projection(xtal, hkl, v, x, y) for v in change]
        sigma = pot.map_uncertainty(here, rows, x, y, density)
        fig = Figure(figsize=A4)
        fig.text(0.08, 0.95, f"{title}, mean along the beam", size=16,
                 color=INK, weight='bold')
        fig.text(0.08, 0.915, "Up is x_direction. Red is more "
                 + ("electrons" if density else "positive potential")
                 + f", blue less, in {unit}.\nUncertainty: from the refined "
                 "structure factors. Those that were not refined are as in the "
                 "model.", size=8, color=GREY, va='center')
        top = max(np.percentile(np.abs(m), 99.8) for m in maps) + 1e-12
        for k, (image, name) in enumerate((
                (maps[0], "refined - model"), (maps[1], "refined - neutral atoms"),
                (maps[2], "model - neutral atoms"),
                (maps[0] / (sigma + 0.02 * sigma.max() + 1e-12),
                 "(refined - model)/uncertainty"))):
            ax = fig.add_axes([0.09 + 0.46 * (k % 2), 0.53 - 0.42 * (k // 2),
                               0.37, 0.33])
            limit = top if k < 3 else 5
            picture = ax.imshow(image, cmap=diverging, vmin=-limit, vmax=limit,
                                origin='lower',
                                extent=(-width, width, -height, height))
            for name_, marker in zip(names, "o^sDvP*X" * 5):
                p = np.array([a[0] for a in atoms if a[1] == name_])
                ax.plot(p[:, 1], p[:, 0], marker, color=INK, markersize=3.5,
                        fillstyle='none', markeredgewidth=0.7, label=name_)
            ax.set_xlim(-width, width), ax.set_ylim(-height, height)
            tidy(ax)
            ax.grid(False)
            ax.set_title(name, size=9, color=INK, loc='left')
            ax.set_xlabel("\u00c5", size=8, color=GREY)
            bar = fig.colorbar(picture, ax=ax, fraction=0.045, pad=0.03)
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=7, colors=GREY)
            if k == 3:
                ax.legend(fontsize=7, loc='upper left', ncols=len(names),
                          bbox_to_anchor=(0, -0.12), frameon=False)
        fig.text(0.08, 0.05, "Median uncertainty of refined - model: "
                 f"{np.median(sigma):.2g} {unit}", size=8, color=INK)
        pdf.savefig(fig, dpi=150)


def distortion_graph(page, here):
    """size and direction of the distortion that all patterns share"""
    cbed, rc = here[5], here[6]
    if rc.best_distortion is None:
        return
    u = sim.displacement(cbed, rc.best_distortion, 0)
    n = u.shape[1]
    page.space(0.42)
    page.heading("Distortion")
    page.text("Displacement between experiment and simulation, for the 000 "
              f"pattern. The longest arrow is {np.hypot(*u).max():.2f} pixels.",
              8, GREY)
    page.y -= 0.28
    ax = page.fig.add_axes([0.12, page.y, 0.40, 0.28])
    step = max(n // 14, 1)
    k = np.arange(step // 2, n, step)
    ax.quiver(k, k, u[1][np.ix_(k, k)], u[0][np.ix_(k, k)], color=BLUE,
              angles='xy')
    ax.set_aspect('equal')
    ax.set_xlim(0, n), ax.set_ylim(n, 0)
    tidy(ax)


def settings_page(page, rc):
    """the settings in felix.inp"""
    page.new("Settings in felix.inp")
    settings = px.read_inp_file(os.path.join(rc.path, 'felix.inp'))
    for name, value in settings.items():
        page.text(f"{name} = {value!r}", 8)


# ---------------------------------------------------------------------------
# cRED data
# ---------------------------------------------------------------------------
def cred_mosaic_rows(data):
    """rows of the table: mosaic and bending, if single frames were fitted"""
    if not data.by_frame or data.blur_sigma is None:
        return []
    sigma = np.sqrt(np.diag(data.blur_sigma))
    if len(data.blur) == 3:
        rows = [("Mosaic, half width", f"{data.blur[0]:.4f} +/- {sigma[0]:.4f} "
                 "degrees")]
    else:
        rows = [("Mosaic, tilts about " + " ".join(f"{x:+.2f}" for x in axis)
                 + " (x = a, z = c*)", f"{w:.4f} +/- {e:.4f} degrees")
                for w, axis, e in zip(*cred.principal_widths(
                    data.blur[:-2], data.blur_sigma[:-2, :-2]))]
    return rows + [("Bending about the rotation axis",
                    f"{data.blur[-2]:.3f} +/- {sigma[-2]:.3f} degrees for "
                    f"{100*data.blur[-1]:.0f} +/- {100*sigma[-1]:.0f} %")]


def cred_summary(page, here, data, seconds):
    """first page for cRED data"""
    xtal, bloch, rc = here[0], here[4], here[6]
    page.new(f"{xtal.chemical_formula}: cRED refinement report")
    page.text(f"{time.strftime('%d %B %Y, %H:%M')}.  Felix {px.get_git()[:8]}.  "
              f"{seconds/60:.1f} minutes, {rc.iter_count} simulations.", 8, GREY)
    page.text(os.path.join(rc.path, rc.cred_file), 8, GREY)
    compare = cred.Comparison(data, rc)
    fit, f = data.simulated, np.sqrt(np.maximum(compare.measured, 0))
    r = np.abs(f - np.sqrt(np.maximum(fit, 0))).sum() / f.sum()
    error = np.abs(cred.bragg_error(xtal, bloch, data)[0])
    angle = np.degrees(data.angle)
    page.table(("Match, thickness, orientation", ""), [
        ("R factor of the amplitudes", f"{100*r:.2f} %"),
        ("wR of the intensities", f"{100*np.sqrt(rc.misfit_final):.2f} %"),
        ("Thickness" + ("" if rc.plate == 0 else " of the plate"),
         f"{rc.refined_thickness/10:.2f} +/- {rc.thickness_sigma/10:.2f} nm"),
        ("Spread of thickness, standard deviation",
         f"{100*rc.thickness_spread:.1f} +/- {100*rc.spread_sigma:.1f} %"
         if rc.thickness_spread else "none"),
        ("Angular width of the beam, half width",
         f"{rc.beam_spread:.4f} +/- {rc.beam_sigma:.4f} degrees"
         if rc.beam_spread else "none"),
        *cred_mosaic_rows(data),
        ("Reflections (crossings of the Ewald sphere)", len(data.hkl)),
        ("Frames, angles", f"{len(angle)}, {angle[0]:.1f} to {angle[-1]:.1f} "
         "degrees"),
        ("Difference of Bragg positions, median and 90%",
         f"{np.median(error):.4f}, {np.percentile(error, 90):.4f} degrees"),
        ("Beams, mean", bloch.n_beams),
        ("Space group", f"{xtal.space_group}, number "
         f"{xtal.space_group_number}")], (0.45, 0.39))
    result_tables(page, here)


def cred_joint_summary(page, here, sets, seconds):
    """first page for several cRED data sets that were refined together"""
    xtal, rc = here[0], here[6]
    page.new(f"{xtal.chemical_formula}: joint cRED refinement report")
    page.text(f"{time.strftime('%d %B %Y, %H:%M')}.  Felix {px.get_git()[:8]}.  "
              f"{seconds/60:.1f} minutes, {rc.iter_count} simulations.", 8, GREY)
    page.text(rc.path, 8, GREY)
    rows = []
    for h, data in sets:
        own, compare = h[6], cred.Comparison(data, h[6])
        page.text(f"{own.data_number}: {own.cred_file}", 8, GREY)
        f = np.sqrt(np.maximum(compare.measured, 0))
        r = np.abs(f - np.sqrt(np.maximum(data.simulated, 0))).sum() / f.sum()
        rows.append((own.data_number, len(data.hkl), f"{100*r:.2f} %",
                     f"{100*np.sqrt(own.misfit_final):.2f} %",
                     f"{own.refined_thickness/10:.1f} +/- "
                     f"{own.thickness_sigma/10:.1f} nm",
                     f"{own.beam_spread:.4f} +/- {own.beam_sigma:.4f}"
                     if own.beam_spread else "none",
                     f"{np.median(np.abs(cred.bragg_error(h[0], h[4], data)[0])):.4f}",
                     f"{100*own.data_share:.0f} %"))
    page.table(("data set", "reflections", "R", "wR", "thickness",
                "beam spread, degrees", "Bragg positions, degrees", "weight"), rows,
               (0.07, 0.09, 0.08, 0.08, 0.14, 0.15, 0.17, 0.06))
    page.text(f"Weighted figure of merit: {100*rc.misfit_final:.3f} %. "
              f"Space group {xtal.space_group}, number {xtal.space_group_number}. "
              + ("Each data set has its own displacement parameters. " if max(
                  rc.variable_data) else "") + "The structure below is for data set 1, "
              "the others are in their .cif.", 8, GREY)
    for h, data in sets:
        if cred_mosaic_rows(data):
            page.table((f"Data set {h[6].data_number}", ""), cred_mosaic_rows(data),
                       (0.45, 0.39))
    result_tables(page, here)


def joint_summary(page, here, parts, seconds):
    """first page for several sets of LACBED patterns refined together"""
    xtal, rc = here[0], here[6]
    page.new(f"{xtal.chemical_formula}: joint refinement report")
    page.text(f"{time.strftime('%d %B %Y, %H:%M')}.  Felix {px.get_git()[:8]}.  "
              f"{seconds/60:.1f} minutes, {rc.iter_count} simulations.", 8, GREY)
    page.text(rc.path, 8, GREY)
    rows = []
    for h in parts:
        own = h[6]
        page.text(f"{own.data_number}: {own.data_folder}", 8, GREY)
        rows.append((own.data_number, px_vector(own.incident_beam_direction),
                     np.count_nonzero(h[5].weight),
                     f"{100*own.misfit_final:.3f} %", f"{100*own.best_fit:.3f} %",
                     f"{own.refined_thickness/10:.2f} +/- "
                     f"{own.thickness_sigma/10:.2f} nm",
                     f"{own.convergence_angle:.4f}", f"{own.blur_radius:.2f}",
                     f"{np.linalg.norm(own.best_distortion):.2f}"
                     if own.best_distortion is not None else "none",
                     f"{100*own.data_share:.0f} %"))
    page.table(("data set", "beam", "patterns", "merit", "all pixels", "thickness",
                "convergence", "blur", "distortion", "weight"), rows,
               (0.07, 0.09, 0.07, 0.08, 0.08, 0.15, 0.10, 0.06, 0.08, 0.06))
    page.text(f"Weighted figure of merit: {100*rc.misfit_final:.3f} %. Space "
              f"group {xtal.space_group}, number {xtal.space_group_number}. "
              "Convergence angle in 1/\u00c5, blur and distortion in pixels."
              + (" The structure below is for data set 1, the others are in their "
                 ".cif." if any(rc.variable_data[i] and 22 <= t <= 28 for i, t in
                                enumerate(rc.refined_variable_type)) else ""),
              8, GREY)
    result_tables(page, here)


def cred_orientation_page(page, here, data):
    """corrections of the orientation, and what is left"""
    error, frames = cred.bragg_error(here[0], here[4], data)
    page.new("Orientation")
    page.text("The rotation of the crystal that the observed Bragg positions "
              "need in addition to the constant speed and the orientation matrix "
              "in the .cif_pets file.", 8, GREY)
    number_ = np.arange(len(data.angle)) + 1
    for k, name in enumerate(("about the rotation axis",
                              "at right angles to it and to the beam")):
        page.heading("Correction " + name)
        ax = page.axes(0.15, below=0.045)
        ax.plot(number_, np.degrees(data.turn[:, k]), color=BLUE, linewidth=1.5)
        ax.set_xlabel("frame", size=8, color=GREY)
        ax.set_ylabel("degrees", size=8, color=GREY)
    page.heading("Remaining difference of each reflection")
    ax = page.axes(0.2, below=0.045)
    ax.plot(data.centre + 1, error, '.', color=BLUE, markersize=4)
    limit = 1.3 * np.percentile(np.abs(error), 99)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("frame", size=8, color=GREY)
    ax.set_ylabel("degrees", size=8, color=GREY)
    page.text(f"Predicted - observed frame: median size {np.median(np.abs(frames)):.2f}"
              f", 90% below {np.percentile(np.abs(frames), 90):.2f} frames. "
              f"{np.sum(np.abs(error) > limit)} reflections are outside the "
              "graph.", 8, GREY)


def cred_match_page(page, here, data):
    """observed and calculated amplitudes, and the worst reflections"""
    xtal, rc = here[0], here[6]
    compare = cred.Comparison(data, rc)
    measured = np.maximum(compare.measured, 0)
    f, f_c = np.sqrt(measured), np.sqrt(np.maximum(data.simulated, 0))
    f, f_c = 100 * f / f.max(), 100 * f_c / f.max()
    g = np.linalg.norm(data.hkl @ xtal.t_mat_cr2or.T, axis=1) / (2 * np.pi)
    page.new("Match of the reflections")
    page.heading("Amplitudes, relative to the largest")
    ax = page.axes(0.3, width=0.44, below=0.05)
    ax.plot([0, 105], [0, 105], color=LINE, linewidth=1)
    ax.plot(f_c, f, '.', color=BLUE, markersize=4)
    ax.set_xlabel("calculated", size=8, color=GREY)
    ax.set_ylabel("observed", size=8, color=GREY)
    edges = np.quantile(g, np.linspace(0, 1, 7))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (g >= a) & (g <= b)
        rows.append((f"{a:.2f} - {b:.2f}", k.sum(), f"{100*np.abs(f-f_c)[k].sum()/f[k].sum():.1f} %",
                     f"{f[k].sum()/f_c[k].sum():.3f}"))
    page.table((Left("|g|, 1/\u00c5"), "reflections", "R", "observed/calculated"),
               rows, (0.2, 0.15, 0.15, 0.2))
    miss = (data.simulated - compare.measured) * np.sqrt(compare.weight)
    page.heading("Largest differences")
    worst = np.argsort(-np.abs(miss))[:14]
    page.table((Left("h k l"), "frame", "observed", "calculated",
                "difference / error"), [
        (" ".join(map(str, data.hkl[i])), f"{data.centre[i]+1:.0f}",
         f"{f[i]:.1f}", f"{f_c[i]:.1f}", f"{miss[i]:+.1f}") for i in worst],
        (0.2, 0.12, 0.15, 0.15, 0.2))


def cred_thickness_page(page, here, data):
    """misfit against thickness, for ranges of |g| and for all reflections"""
    rc = here[6]
    page.new("Figure of merit and thickness")
    g = np.linalg.norm(data.hkl @ here[0].t_mat_cr2or.T, axis=1) / (2 * np.pi)
    edges = np.quantile(g, np.linspace(0, 1, 9))
    for title, scan in (("Refined structure", rc.thickness_final),
                        ("First comparison, before the refinement",
                         rc.thickness_scan)):
        if scan is None or scan[1].shape[1] != len(g):
            continue
        page.heading(title)
        ax = page.axes(0.33, below=0.055)
        t, foms = scan[0] / 10, 100 * scan[1]
        for i in range(8):
            k = (g >= edges[i]) & (g <= edges[i+1])
            ax.plot(t, foms[:, k].mean(axis=1), color=blues(0.15 + i / 9),
                    linewidth=1.2, label=f"{edges[i]:.2f}-{edges[i+1]:.2f}")
        ax.plot(t, foms.mean(axis=1), 'o-', color=RED, markersize=4,
                label="all")
        ax.legend(title="|g|, 1/\u00c5", fontsize=7, title_fontsize=7,
                  frameon=False)
        ax.set_xlabel("thickness, nm", size=8, color=GREY)
        ax.set_ylabel("figure of merit (wR\u00b2), %", size=8, color=GREY)


def cred_curves_page(page, here, data, columns=4, rows=6):
    """rocking curves of the strongest reflections"""
    constant, mosaic, curves = data.width
    page.new("Rocking curves")
    page.text("Points: observed intensity in each frame, line: simulation. The "
              "area of a simulated curve has the common scale. The widths come "
              "from all curves together and were not used in the refinement: "
              f"Lorentzians with half widths {1000*constant:.2f}e-3 1/\u00c5 and "
              f"{mosaic:.4f} degrees"
              + (" in addition to beam_spread" if here[6].beam_spread else "")
              + ". Every "
              "tenth of the reflections in order of intensity.", 8, GREY)
    total = data.total(data.counts)
    order = np.argsort(-total)
    chosen = order[::max(min(10, len(order) // (columns * rows)), 1)]
    for n, i in enumerate(chosen[:columns * rows]):
        k = slice(data.first[i], data.first[i+1])
        frame, counts, curve = data.frame[k] + 1, data.counts[k], curves[k]
        near = np.abs(frame - 1 - data.centre[i]) < 25
        ax = page.fig.add_axes([0.08 + 0.225 * (n % columns),
                                0.75 - 0.135 * (n // columns), 0.18, 0.095])
        top = counts.max()
        ax.plot(frame[near], counts[near] / top, '.', color=INK, markersize=3)
        by = np.argsort(frame[near])
        ax.plot(frame[near][by], curve[near][by] / top, color=BLUE,
                linewidth=1.2)
        tidy(ax)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.tick_params(labelsize=6)
        ax.set_title(" ".join(map(str, data.hkl[i])), size=7, color=INK)
    page.y = 0.05


CURVE_ORDERS = ("frame", "hkl", "intensity", "misfit")


def curve_order(data, compare, order):
    """the numbers of the reflections in one of the orders in CURVE_ORDERS"""
    if order == "hkl":
        return np.lexsort((data.centre, *data.hkl.T[::-1]))
    return np.argsort({"frame": data.centre, "intensity": -compare.measured,
                       "misfit": -compare.misfit(data.simulated)}[order],
                      kind="stable")


def draw_curve(ax, frame, counts, error, curve=None):
    """
    One rocking curve, observed (points with error bars) and simulated (line).
    Frames far from the reflection are not shown.
    """
    by = np.argsort(frame)
    frame, counts, error = frame[by] + 1, counts[by], error[by]
    size = np.maximum(counts, 0) if curve is None else curve[by]
    inside = frame[size > (0.1 if curve is None else 0.02) * size.max()]
    top = frame[np.argmax(counts)]
    k = (frame >= min(inside.min(), top) - 5) & (frame <= max(inside.max(), top) + 5)
    ax.axhline(0, color=LINE, linewidth=0.8)
    ax.errorbar(frame[k], counts[k], error[k], fmt=".", color=INK, markersize=3,
                elinewidth=0.6)
    if curve is not None:
        ax.plot(frame[k], curve[by][k], color=BLUE, linewidth=1.2)
    tidy(ax)
    ax.grid(False)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    ax.tick_params(labelsize=5.5, pad=1.5, length=2)


def write_curves(here, data, columns=5, rows=8):
    """
    writes *_rocking_curves.pdf, observed and simulated rocking curves of every
    reflection, in the order given by rc.plot_curves
    """
    xtal, rc = here[0], here[6]
    constant, mosaic, curves = data.width
    compare = cred.Comparison(data, rc)
    size = np.linalg.norm(data.hkl @ xtal.t_mat_cr2or.T, axis=1) / (2 * np.pi)
    order = curve_order(data, compare, rc.plot_curves)
    items = []
    for i in order:
        k = slice(data.first[i], data.first[i+1])
        items.append((data.hkl[i], f"frame {data.centre[i]+1:.0f}   {size[i]:.2f} 1/\u00c5\n"
                      f"obs/calc {compare.measured[i]/max(data.simulated[i], 1e-9):.2f}",
                      (data.frame[k], data.counts[k], data.error[k], curves[k])))
    for reason, hkl, centre, *curve in data.left_out:
        items.append((hkl, f"frame {centre+1:.0f}, not used:\n{reason}", curve))
    name, folder = sim.output_names(xtal, rc)
    path = os.path.join(folder, f"{name}_rocking_curves.pdf")
    note = (
        "Points: observed, with the error given by PETS2. Line: simulated, summed "
        "over the angles in each frame. Axis: frame number. Each graph has its "
        "own intensity scale, but the simulation has the common scale of all "
        "reflections, not a scale for each one. Obs/calc: ratio of the "
        "integrated intensities. The line is broadened by a Lorentzian with "
        f"half widths {1000*constant:.2f}e-3 1/\u00c5 and {mosaic:.4f} degrees, the "
        "same for all reflections"
        + (", in addition to beam_spread" if rc.beam_spread else "")
        + f". Thickness {rc.refined_thickness/10:.1f} nm. "
        f"{len(order)} reflections in order of {rc.plot_curves}"
        + (f", then {len(data.left_out)} that were not used." if data.left_out
           else "."))
    try:
        with PdfPages(path) as pdf:
            for start in range(0, len(items), columns * rows):
                part = items[start:start + columns * rows]
                fig = Figure(figsize=A4)
                fig.text(0.05, 0.965, f"{xtal.chemical_formula}"
                         + (f", data set {rc.data_number}" if rc.data_number
                            else "") + ": rocking curves "
                         f"{start+1} - {start+len(part)} of {len(items)}", size=13,
                         color=INK, weight="bold")
                fig.text(0.05, 0.958, textwrap.fill(note, 150) if start == 0 else
                         "Points: observed. Line: simulated.", size=7, color=GREY,
                         va="top")
                for n, (hkl, text, curve) in enumerate(part):
                    x = 0.05 + 0.185 * (n % columns)
                    y = 0.813 - 0.1125 * (n // columns)
                    ax = fig.add_axes([x, y, 0.165, 0.066])
                    draw_curve(ax, *curve)
                    fig.text(x, y + 0.087, " ".join(map(str, hkl)), size=7.5,
                             color=INK, weight="bold", va="top")
                    fig.text(x + 0.165, y + 0.087, text, size=5.5, color=GREY,
                             va="top", ha="right")
                pdf.savefig(fig)
    except PermissionError:
        print(f"***{path} is open in another program, no rocking curves "
              "written***")
        return None
    print(f"Rocking curves of {len(items)} reflections saved in {path}")
    return path


def write_cred_report(here, sets, seconds):
    """
    writes *_report.pdf for cRED data, see cred.run.  sets = [(here, data), ...],
    one for each data set
    """
    xtal, rc = here[0], here[6]
    name, folder = sim.output_names(xtal, rc)
    path = os.path.join(folder, f"{name}_report.pdf")
    try:
        with PdfPages(path) as pdf:
            page = Pages(pdf)
            if len(sets) > 1:
                cred_joint_summary(page, here, sets, seconds)
            else:
                cred_summary(page, *sets[0], seconds)
            stages_page(page, here)
            for h, data in sets:
                page.close()
                page.prefix = f"Data set {h[6].data_number}: " if len(sets) > 1 else ""
                cred_orientation_page(page, h, data)
                cred_match_page(page, h, data)
                cred_curves_page(page, h, data)
                cred_thickness_page(page, h, data)
            page.close()
            page.prefix = ""
            if rc.n_variables > 1:
                correlation_page(page, here)
            if xtal.structure_factors:
                structure_factor_page(page, here)
                page.close()
                potential_pages(pdf, here)
            settings_page(page, rc)
            page.close()
    except PermissionError:
        print(f"***{path} is open in another program, no report written***")
        return None
    print(f"Report saved in {path}")
    return path


def write_report(here, seconds, parts=None):
    """
    writes *_report.pdf in the folder with the results.  parts : several data
    sets, see joint.run
    """
    xtal, rc = here[0], here[6]
    name, folder = sim.output_names(xtal, rc)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_report.pdf")
    try:
        with PdfPages(path) as pdf:
            page = Pages(pdf)
            if parts:
                joint_summary(page, here, parts, seconds)
            else:
                summary(page, here, seconds)
            stages_page(page, here)
            if parts and rc.correlation is not None and rc.n_variables > 1:
                correlation_page(page, here)
            for h in parts or [here]:
                page.close()
                page.prefix = h[6].set_name
                pattern_report(pdf, page, h)
            page.prefix = ""
            settings_page(page, rc)
            page.close()
    except PermissionError:
        print(f"***{path} is open in another program, no report written***")
        return None
    print(f"Report saved in {path}")
    return path


def pattern_report(pdf, page, here):
    """the pages about one set of LACBED patterns"""
    xtal, rc = here[0], here[6]
    if rc.thickness_scan or rc.thickness_final:
        thickness_page(page, here)
    patterns_page(page, here)
    if rc.correlation is not None and rc.n_variables > 1 and not rc.data_number:
        correlation_page(page, here)
    if xtal.structure_factors:
        structure_factor_page(page, here)
        page.close()
        potential_pages(pdf, here)
        page.new("Distortion of the patterns")
    distortion_graph(page, here)
    if rc.check_results:
        checks_page(page, here)
    page.close()
    compare_pages(pdf, here)
    specific_pages(pdf, here)
