# Felix reference: settings, output and method

Contents: [input files](#input-files), [strategy options](#strategy-options),
[continuous rotation data (cRED)](#continuous-rotation-data-cred), [electron channelling patterns](#electron-channelling-patterns),
[output](#output), [how it works](#how-it-works), [old versions](#results-from-old-versions).

See also the [quick start](../README.md), [how to do it step by step](refinement_guide.md) and [the code](code.md).

## Input files

| File | What it is |
|---|---|
| `felix.cif` | Starting structure. Any space group and setting. Atoms with the same coordinates share a site; the total occupancy should not be more than 1. For charge refinement add `_atom_site_pv` (valence electrons) and, if known, `_atom_site_kappa` |
| `felix.hkl` | The patterns to calculate, one `[h, k, l]` on each line. One of each set of equivalent patterns is enough. 000 is always included |
| `felix.inp` | Settings, `name = value`. All of them are explained at the top of [the file in the main folder](../felix.inp) |
| `DM3_{size}x{size}/` | Experimental patterns, square `.dm3` images with `size = 2*image_radius`, with the indices in the name, `anything_+1-1+0.dm3`. One material only. Pixels that are exactly 0 have no data |

In the patterns the vector `x_direction` points up. A pixel is the direction of the incident beam,
the same for all patterns, and `convergence_angle` is half the width of the pattern in 1/Å.

## Strategy options

These settings in `felix.inp` are all optional. Without them Felix does one refinement, as before.

| Setting | Meaning |
|---|---|
| `refine_stages` | A list of refine modes, one after the other, e.g. `['BDH', 'BCDH']`. Each starts from the result of the last. Felix tests if every stage is a significant improvement. With charge (J or K) in a later stage, the stages before it use neutral atoms |
| `indexing_test` | 1 = try the other ways to index the patterns that the lattice allows but the crystal does not, e.g. +*c* and −*c* of a polar crystal, and use the best |
| `data_symmetry` | Number of symmetry operations found in the data, to compare with the calculation |
| `checks` | A list of tests of the result, see below |
| `profile_variables` | For the check `'profile'`: which variables, numbered from 1 as in the report. Default: occupancies |
| `absorption_scale` | Multiplies the Bird & King absorption, default 1 |
| `atomic_sites = []` | All atoms. Mode C then only refines the occupancy of shared sites, unless `occupancy_sites` is given |
| `equal_b = [[1, 3]]` | The site of atom 1 and that of atom 3 have the same B (mode D) or U<sub>ij</sub> (mode E), for sites that one zone axis can't separate |
| `same_kappa` | 1 = one kappa for all atoms of an element (mode K). Default 0, one for each atom |
| `charge_groups` | Mode J: one variable for a group of atoms, instead of one for each. `[[0, 1], [2, 3], [4, 5, 6]]`: the atoms of a group have the same charge, the variable is their sum, and the last group balances the others. `[{0: 0.7, 1: -0.35, 2: -0.35}]`: assumed charges, the variable is their scale (0 = neutral, 1 = as given) |
| `exchange_sites = [[1, 3]]` | Mode C, cation order: the site of atom 1 and that of atom 3 exchange atoms, and the composition of the crystal stays the same |
| `no_of_ugs`, `ug_list` | Mode A: how many structure factors to refine, or which |
| `auto_beams` | 1 = increase `min_strong_beams` and `min_reflection_pool` at the start until 1.5 times as many make no difference (more than 0.3% as a figure of merit) |
| `map_taper` | Mode A: the changes in the maps fade out over this fraction of the largest refined \|g\| (default 0.4), so that there are no ripples. 0 = a sharp end |
| `ug_max_sigma` | Mode A: only refine structure factors that the patterns can determine to this many volts, e.g. 0.05. The effect of each one is calculated first. 0 = all |
| `thickness_gradient` | Increase of the thickness from the centre to the top and right edges of the patterns, Å. Refined by mode `T` |
| `fix_along_beam` | 1 = don't refine coordinates and *U*<sub>ij</sub> along the beam, which often have no effect in one zone axis |
| `pdf_report` | 1 = write the report (default), 0 = print the details on the screen |
| `save_corrected` | 1 = also save the measured patterns with the distortion taken out (default 0), see [below](#patterns-corrected-for-distortion) |

| Check | What it does | Time, compared with one refinement |
|---|---|---|
| `'patterns'` | leaves out a quarter of the patterns, four times | about 0.5 |
| `'model'` | changes the absorption by 10 %, the blur by 0.2 pixels, the table of scattering factors, and the intensity scale | about 1 |
| `'beams'` | 1.5 times as many beams | about 0.2 |
| `'start'` | the whole refinement again, from a different starting point | 1 |
| `'recover'` | the whole refinement again with simulated data, for which the answer is known | 1 |
| `'profile'` | keeps one variable at four other values and refines the rest | about 0.5 |

## Several sets of LACBED patterns

One structure can be refined against several sets of patterns, e.g. from different thicknesses or zone axes. Put each in its
own folder, with its `DM3_{size}x{size}` folder and `felix.hkl` (if this is missing, the one next to `felix.inp` is used):

```
data_folders = ['thick', 'thin']
initial_thickness = [800.0, 500.0]
final_thickness = [1000.0, 700.0]
```

These settings can have a list with one value for each data set, or one value for all: `initial_thickness`,
`final_thickness`, `delta_thickness`, `incident_beam_direction`, `x_direction`, `normal`, `convergence_angle`,
`accelerating_voltage_kv`, `image_radius`, `image_binning`, `blur_radius`, `thickness_gradient`, `background_order`,
`data_symmetry`, `min_reflection_pool`, `min_strong_beams` and `accurate_beams`. For directions that is a list of lists,
`incident_beam_direction = [[0, 0, 1], [1, 1, 4]]`.

* **The same for all:** coordinates, occupancies, lattice parameters, kappa and charges, and the voltage unless there is a
  list of them.
* **Different for each data set:** thickness and its gradient, distortion, convergence angle, blur, scale and background, and
  the displacement parameters. Use `separate_b = 0` if all data were taken at the same temperature: then they are the same too.

**Weights.** A data set counts according to its number of patterns divided by its misfit, so that a bad one does not spoil the
result of a good one. The weights are found again when the refinement has converged, until they no longer change. They are in
the log and the report, and the figure of merit of a joint refinement is the mean with these weights. `data_weighting = 0` uses
the same weight for all patterns. Even so a much worse data set adds little: the uncertainties may not be smaller than those of the
best one alone, please compare them.

For the uncertainties, the same pattern in two data sets with the same beam
direction counts as one measurement, since most errors of the model are the same in both. So a second thickness makes them
smaller only if it has different information. Each data set has its own patterns, thickness graph and `*_refined.cif`, with its
number in the name, and its own pages in the report. The checks in `checks`, mode A (structure factors) and mode O are only for
one data set. LACBED patterns and cRED data can't be refined together.

## Continuous rotation data, cRED

For 3D electron diffraction data that were processed with [PETS2](http://pets.fzu.cz/). The structure is refined
against the integrated intensities, with the same Bloch-wave calculation, scattering factors, absorption, refine
modes (A, B, C, D, E, F, G, I, J, K) and stages as for D-LACBED patterns. Put these in a folder and run
`felixrefine.py` there; `felix.hkl` and images are not needed. [examples/cRED](../examples/cRED) has all of them for silicon.

* `felix.cif`, with the same unit cell axes as in PETS
* `felix.inp`, with `cred_file` and the other settings below
* the `.cif_pets` file, which has the orientation matrix and the angle of each frame
* the file with the rocking curves, `reflprofiles_*.dat`. Without it the intensities in the `.cif_pets` file are
  used, for each reflection the virtual frame that has it closest to the middle

| Setting | Meaning |
|---|---|
| `cred_file` | Name of the `.cif_pets` file. This is what switches cRED on. A list of names = several data sets, refined together, see below |
| `cred_profiles` | Name of the file with rocking curves |
| `cred_frames` | Name of the detector frames, e.g. `'frames/*.tif'`. Felix then measures the rocking curves itself, see below. Default `''`, use those of PETS |
| `pixel_size` | With `cred_frames`: size of a pixel in 1/Å, `aperpixel` in the `.pts` file of PETS. It is refined, but has to be right within a few % |
| `beam_centre` | With `cred_frames`: position (x, y) of the direct beam in pixels. Default (0, 0) = find the brightest spot. Needed if there is a beam stop |
| `spot_radius` | With `cred_frames`: radius of the spots in pixels. Default 0 = find it |
| `cred_resolution` | With `cred_frames`: largest \|g\| to measure, 1/Å. Default 0 = the same as in the PETS data |
| `cred_signal` | With `cred_frames`: smallest intensity to use, relative to its error, default 10 |
| `orientation_window` | Half the width, in frames, of the rolling window that is used to correct the orientation, default 25. 0 = one correction for all frames |
| `g_limit`, `min_strong_beams` | The beams: largest \|g\| in 1/Å (0 = 3.0), and how many are included fully in each group of 4 frames. This is a (root mean square) average: frames with many important beams get more and others fewer, for the same time |
| `thickness_spread` | Standard deviation of the thickness, relative. A value above 0 is a starting value and is refined. Default 0, the same thickness everywhere |
| `beam_spread` | Angular spread of the beam: half width at half maximum of a Lorentzian, in degrees. A value above 0, e.g. 0.02, is a starting value and is refined. Default 0, a parallel beam. Takes about 9 times longer |
| `scale_points` | The scale of the simulation is linear between this number of points in the rotation, for an illuminated volume that changes. Default 1 = constant |
| `cred_error` | Relative error of an intensity, in addition to the sigma of PETS, default 0.05 |
| `fit_frames` | 1 = compare every frame of each rocking curve. Default 0, only integrated intensities |
| `frame_error` | With `fit_frames`: error of each frame, relative to the maximum of its curve, default 0.03 |
| `position_error` | With `fit_frames`: error of the position of a curve, in degrees of rotation, default 0.01 |
| `anisotropic_mosaic` | With `fit_frames`: 1 = the mosaic spread depends on the direction in the crystal, 6 numbers instead of 1. Default 0 |
| `separate_b` | With several data sets: 1 = each has its own displacement parameters (default), 0 = the same for all |
| `plate` | 1 = the crystal is a plate with the surface normal `normal`, so its thickness along the beam changes. Default 0 |
| `plot_curves` | Writes `*_rocking_curves.pdf`, with simulated and observed rocking curves of every reflection, in this order: `'frame'`, `'hkl'`, `'intensity'` or `'misfit'` (worst first). Default `''`, no plot. Also for `refine_mode = 'S'`. Reflections that were not used are at the end |

**Detector frames.** With `cred_frames` only the unit cell, the orientation and a first list of strong reflections are
taken from PETS. The positions of the spots are calculated from the orientation, for all reflections that cross the
Ewald sphere, so weak ones and those with small angles are not lost. The direction of the rotation axis on the detector
(also for a mirror image), the pixel size, distortions and a drift of the direct beam are found by least squares. Each
spot is added up inside a circle, and the background comes from a ring around it, at the same distance from the direct
beam. Reflections that touch the direct beam are left out, and the error includes 2% of strong spots nearby. Check the
lines that are printed: spots should be less than about half a pixel from the calculated positions. The curves are
written to `*_profiles.dat`, which can be used as `cred_profiles` (without `cred_frames`) to save time. The frames are read
in the order of their names, and there must be as many as in PETS. `.tif` needs the package `tifffile`, a `.npy` file
with all frames needs nothing, other formats need `fabio`. Bad pixels are not treated, and the counts should be
linear, without saturation.

**Orientation.** The frame where each reflection should be is predicted from the orientation matrix, and compared with
the centre of its rocking curve. The stage does not turn with a perfectly constant speed about a fixed axis, so the
correction is found by least squares for the reflections in a rolling window. The error that is printed is for
reflections that were left out of the fit. `*_reflections.txt` has the observed and calculated frame of each
reflection and `*_orientation.txt` the orientation of each frame.

**Simulation.** Each frame is an integral over its range of angles, with enough steps for the thickness of the crystal.
**Angular spread of the beam.** With `beam_spread` each intensity is a weighted average over a Lorentzian range of beam
directions. Directions along the movement of the reflections have no effect on a complete integral, as they are the same as
another time in the rotation. Those at right angles to it change which other reflections are excited, and are
represented by 9 tilts about y. When the width is refined only their weights change. A mosaic spread of the crystal and
small random errors of the orientation have nearly the same effect, so the width is the sum of all of these.

**Derivatives.** With 4 or more variables the derivatives for the least-squares fit are calculated directly, from the
eigenvectors of the structure matrix, and not from one simulation for each variable. Lattice parameters, angles and the
voltage still need simulations. The change of the correction for weak beams is left out, which gives an error of a few
% in the derivatives, but none in the figure of merit.

**Comparison.** The sum of all frames in which a reflection was measured. The figure of merit is *wR*² for intensities;
*R* for amplitudes and *wR* are printed too. The width of the rocking curves is found at the
end, with a Lorentzian, only for the graphs. It does not affect the refinement. With `beam_spread = 0` its angle is a good
starting value for `beam_spread`; otherwise it is only what is needed in addition to `beam_spread`, and should be small. `*_curves.txt` has all curves.

**Single frames.** With `fit_frames = 1` the figure of merit is for complete rocking curves. Their shape depends on the
thickness and on strong structure factors, and is lost in an integrated intensity. The errors of the frames in a curve
are not independent: each curve has an error of its intensity (`cred_error`) and position (`position_error`), and each
frame has one of its own (`frame_error`), so a curve in many frames does not count more. The orientation is refined
again by moving complete simulated curves, as the centroid of an unsymmetrical curve is not at the Bragg position.
Curves are broadened with three parameters, which are refined: the width of a Lorentzian (mosaic spread and beam
divergence), and an exponential distribution of orientations about the rotation axis for a part of the crystal. This
gives a tail on the same side of all curves, as for a bent crystal. *R of the curves* is the sum of all differences
between frames, relative to the counts.

**Anisotropic mosaic spread.** A tilt moves a reflection through the Ewald sphere only if it is about the axis at right
angles to **g** and to the beam. With `anisotropic_mosaic = 1` the half width of tilts about a unit vector **n** is
|M **n**|, where M is a symmetric matrix, fixed to the crystal. Its eigenvalues are the half widths for tilts about three
principal axes, which are printed with their directions in the orthogonal frame of the crystal (x along **a**, z along
**c***). The width of a curve in 1/Å is proportional to |**g**|, as for a range of beam directions, so the two are
different only if the spread depends on the direction. Integrated intensities do not depend on it. Directions that never are
at right angles to the beam during the rotation are not determined well, and have large uncertainties.

**Second tilt.** Angles beta in the `.cif_pets` file are used: the crystal is turned by beta, then by alpha about the
rotation axis. Beta can have any value, but may not change by more than 5 degrees.

**Angles refined by PETS.** If PETS has refined the angles of single frames, their errors can be a large part of the step
between frames, which spoils the simulation. If they are more than 5% of the step, Felix uses a constant speed and a
constant beta instead, and says so. Slow changes are found again from the Bragg positions (`orientation_window`).

**Several data sets.** If `cred_file` is a list, one structure is refined against all data sets, e.g. from several
crystals, or several runs with the same one:

```
cred_file = ['first.cif_pets', 'second.cif_pets']
cred_profiles = ['first.dat', 'second.dat']
initial_thickness = [500.0, 1000.0]
final_thickness = [1000.0, 2000.0]
```

These settings can have a list with one value for each data set, or one value for all: `cred_profiles`, `cred_frames`,
`pixel_size`, `beam_centre`, `spot_radius`, `cred_resolution`, `initial_thickness`, `final_thickness`, `delta_thickness`,
`thickness_spread` and `beam_spread`. All have to use the cell axes and the handedness of `felix.cif`, and the same voltage.

* **The same for all:** coordinates, occupancies, lattice parameters, kappa, charges and structure factors.
* **Different for each data set:** orientation, thickness, its spread, `beam_spread`, mosaic spread and bending, scale, and
  the displacement parameters, which depend on temperature and radiation damage. They are in the list of variables with the
  number of the data set. `separate_b = 0` uses the same ones for all. The *B* of atoms that are not refined stays as in
  `felix.cif` for all data sets.

**Weights.** A data set counts according to its number of reflections divided by its misfit, so that a bad one does not spoil the
result of a good one. The weights are found again when the refinement has converged, until they no longer change. They are in
the log and the report, and the figure of merit of a joint refinement is the mean with these weights. `data_weighting = 0` uses
the same weight for all reflections. Even so a much worse data set adds little: the uncertainties may not be smaller than those of the
best one alone, please compare them.

Refine each one on its own first, with the same settings. Equivalent reflections
of all data sets count as one measurement for the uncertainties. Each data set has its own tables, rocking curves
and `*_refined.cif`, with its number in the name. The files without a number are for all of them, with the displacement
parameters of the first. The report has one first page for all, and then the pages for each.

The checks in `checks` and the refine modes H, T, O and X are only for D-LACBED patterns.

## Electron channelling patterns

The backscattered intensity of a perfect crystal in an SEM against the direction of the beam, for ECCI. Simulation only.
It needs `felix.cif` and `felix.inp`, not `felix.hkl` or images. The
[guide](refinement_guide.md#electron-channelling-patterns) has how to choose the settings and how to compare two domains, and
[examples/ECCI](../examples/ECCI) has a complete `felix.inp`. Settings in `felix.inp`:

| Setting | Meaning |
|---|---|
| `ecp` | 1 = calculate a channelling pattern |
| `accelerating_voltage_kv` | e.g. 20.0 |
| `incident_beam_direction` | The zone axis at the centre, [*uvw*], the way the electrons travel |
| `x_direction` | What points up. This is a **reciprocal** lattice vector, (*hkl*), at right angles to the beam. In a hexagonal or low-symmetry crystal it is not parallel to [*uvw*] with the same numbers |
| `normal` | The surface normal, [*uvw*], pointing into the crystal, like the beam |
| `ecp_angle` | Half the width of the pattern, degrees, default 10 |
| `ecp_depth` | Mean depth of the electrons that carry the contrast, Å, along the beam. A list gives a pattern for each depth in the same calculation, e.g. `[100.0, 300.0, 1000.0]`. 0 (default) = calculate it |
| `ecp_blur` | Standard deviation of the beam directions, degrees, default 0 |
| `ecp_accuracy` | 0 (default) = fast. 1 = more weak beams that interact with each other, up to 3 times slower for large unit cells |
| `image_radius` | Half the size of the pattern in pixels |
| `g_limit` | Largest \|g\| of the beams, 1/Å, without 2π (0 = 2.0) |
| `scatter_factor_method`, `absorption_method`, `debye_waller_constant` | As for LACBED patterns. *B* factors are important here, since thermal vibration smears the atoms |

The thickness, `min_reflection_pool` and `min_strong_beams` have no effect.

The probability that an atom scatters an electron back is taken as proportional to *Z*² and to the intensity of the
electron wave at the atom, smeared by its thermal vibration
([Picard et al. 2014](https://doi.org/10.1016/j.ultramic.2014.07.006)). This is added up over the depth *z* with the weight
exp(−*z*/`ecp_depth`). Electrons that have been lost from the wave by thermal diffuse scattering give no contrast. The result is
the yield relative to a crystal without channelling, which is 1. The files are `*_ecp_{zone}_{kV}_{depth}.tif` (32 bit) and
`.png`, which also shows the edges of the strongest bands with their indices.

* The mean depth changes the contrast and sharpness of the pattern but not the positions of the bands. With `ecp_depth = 0`
  an electron contributes until its first inelastic collision, with the mean free path of the TPP-2M formula
  ([Tanuma et al. 2011](https://doi.org/10.1002/sia.3522)), and a small Monte Carlo simulation gives the probability that it
  escapes after a large-angle collision at each depth. The result is mostly the inelastic mean free path, e.g. 25 nm for Si
  at 20 kV. This is an estimate: electrons may still channel after a collision that changes their direction very little, so
  the real depth can be larger. A comparison with other depths shows what it affects.
* The pattern is a map of the direction of the beam, seen along the beam: tilting the beam towards `x_direction` moves up. An
  image from a microscope may be rotated, or a mirror image of this.
* The crystal is thicker than the depth of the electrons. A thin film on a substrate is not included.
* The surface can be inclined, but not nearly parallel to the beam.
* All beams up to `g_limit` are used, in three groups: strong beams are included fully, weak ones as a perturbation that includes
  how they interact with each other, and the weakest each on its own. The rms error against a calculation with all beams included
  fully, apart from a scale and a constant, is about 3–4 % of the contrast for Si at 20 kV, 8–9 % for SrRuO₃ and 12–14 % for LiNbO₃ at
  10 kV. `ecp_accuracy = 1` makes this about 7–8 % for SrRuO₃ and 11–12 % for LiNbO₃.
* With `g_limit = 0` the finest lines are not quite right. For Si at 10 kV the rms error is 20 % of the contrast in
  single pixels of 0.1°, and 9 % with `ecp_blur = 0.1`. `g_limit = 3.0` makes this 7 % and 4 %, but is slow for large unit cells.

## Output

In `output_folder`, in a folder with the name of the material:

* `*_report.pdf`: the result with uncertainties, warnings, the improvement of each stage, the match
  of each pattern, correlations, checks, all patterns compared with experiment, the patterns that
  determine each variable, and the settings used
* `*_log.txt`: everything that is printed on the screen, written as it happens. After each cycle it has the
  figure of merit, the improvement, the thickness, and the value, uncertainty and change of each variable
* `*_thickness.pdf`, `.png` and `.txt`: figure of merit against thickness for the refined structure, for every
  pattern and the average. The report has this graph too, and the one from before the refinement
* `*_refined.cif`: the refined structure, which can be used as the next `felix.cif`. It has what is needed for
  publication: formula, *Z*, density, electron wavelength, symmetry, sites with uncertainties, and in
  `_refine_special_details` how it was refined and what was kept fixed. Names are those of the IUCr core dictionary,
  apart from some that start with `_felix_` (*B*, and the valence shells). Fill in the items with `?`, such as
  the temperature. checkCIF will still ask for R factors and a list of reflections, which these data don't have
* `*_patterns.pdf`, `.png`: figure for publication, 180 mm wide, of all measured patterns on a common scale
* `*_fit.pdf`, `.png`: the same for experiment, simulation and difference, one pattern of each set that is equivalent
  by symmetry. Patterns without their centre, where the Bragg condition is met, are left out of both
* `*_captions.txt`: captions for these figures
* mode A: `*_structure_factors.txt`, and four maps of the potential in the unit cell, `*.xplor`, which
  [VESTA](https://jp-minerals.org/vesta/en/) can read: refined − model, refined − neutral atoms, model − neutral
  atoms. The report has the same maps, projected along the beam
* a folder of simulated patterns, `.bin` (float64) and `.png`

`plot = 1` also shows graphs on the screen, `plot = 2` more of them. `write_flag = 1` prints more details.

### Patterns corrected for distortion

With `correlation_type = 4` Felix finds one smooth distortion that all patterns share, and moves the simulation to match
the experiment. With `save_corrected = 1` it also moves the experiment the other way, after the refinement, and saves in
the folder `corrected`:

* `*_corrected.tif`: the measured patterns without the distortion, 32 bit, one page for each pattern. 0 = no data
* `*_measured.tif`: the same patterns as they were measured, in the same order
* `*_corrected.txt`: the indices of each page, the size of the distortion and the figure of merit before and after
* the two figures for publication and their captions, with the corrected patterns

The refinement itself does not change. Some things to know:

* All patterns get the same correction (apart from a part proportional to **g**, as in the refinement), so it can't hide
  that one pattern doesn't fit. It can't remove a difference between +**g** and −**g** in intensity either.
* The distortion is found again from each half of the patterns. If the two don't agree there is a warning: don't use the
  corrected patterns then.
* When the convergence angle, the voltage or a lattice parameter is refined, the part of the distortion that looks the
  same is not in the correction (see 5 below).
* Say in a publication that the patterns were corrected, and keep the measured ones.
* Don't refine with the corrected patterns. They have been matched to one structure already.

## How it works

1. **Beams.** The pool holds the `min_reflection_pool` reflections nearest the Bragg condition.
   `min_strong_beams` of them, chosen by how strongly they couple to the incident and output beams,
   are included fully and the rest as a perturbation. The choice is made separately for each of 8 × 8
   parts of the pattern. In a perovskite ⟨001⟩ zone this makes the error about 10 times smaller
   than one choice for the whole pattern, with the same number of beams.
2. **Structure factors** come from the atomic scattering factors, displacement parameters and
   occupancies, with the absorptive part of Bird & King.
3. **Intensities.** The wave at the exit surface is exp(i**A**t) times the incident wave. This is
   calculated with a Chebyshev series rather than from the eigenvectors of **A**. It gives the same
   result, all thicknesses at once, and is much faster. Each pixel can have its own thickness (a
   wedge). Pixels without data are left out during a refinement.
4. **Symmetry.** Pixels that are equivalent, because of the symmetry of the *model*, the beam
   direction and the surface normal, are only calculated once. This needs a mirror or axis that
   fits the grid of pixels, so `x_direction` should be along a mirror line.
5. **Comparison.** The figure of merit is the mean over all patterns of (1 − correlation), 0 % is
   perfect. With `common_scale = 1` all patterns have the same intensity scale, so their relative
   intensities count too. One smooth distortion, the same for all patterns, is allowed at a cost.
   Its magnification is left out when the convergence angle or voltage is refined, since these look the
   same, and all terms linear in position and **g** when a lattice parameter is refined.
6. **Refinement** is Levenberg–Marquardt least squares for all variables, the
   thickness and the distortion together. The derivatives need one simulation for each variable,
   and are corrected after each step (Broyden) rather than calculated again.
7. **Uncertainties** come from the scatter between patterns. Neighbouring pixels are not independent
   measurements, so counting pixels would make the uncertainties far too small.

## Results from old versions

Please repeat refinements made with these versions. The figure of merit does not show the problem.

* Between 13 April 2026 (f00d999) and 37bc8e5 the atomic numbers of Ne, Ca, Zn, Zr, Sn, Nd, Yb, Hg, Th and Fm
  were wrong (e.g. Ca = 2, Sn = 5).
* Before the `improvements` branch the Bird & King absorption fell off much too quickly with scattering angle:
  the table was read at *s* = *g*/2, but *g* in Felix includes a factor 2&pi;, so it has to be *s* = *g*/4&pi;. The
  tests compare it with a direct integration of the thermal diffuse scattering.
* Before this version, least squares could stop too early, by about one standard deviation,
  as the derivative for the convergence angle was not accurate enough.
* The old method with one variable at a time (`refine_method = 0`, parabolas) has been removed. It needed more
  simulations when variables are correlated and gave no uncertainties. An old `felix.inp` can still be used.
