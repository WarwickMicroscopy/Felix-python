# Felix-python

Bloch-wave simulation of electron diffraction, and refinement of crystal structures from digital
large-angle convergent-beam electron diffraction (D-LACBED) patterns, or continuous rotation data
([cRED](#continuous-rotation-data-cred)).

Contents: [quick start](#quick-start), [input files](#input-files),
[strategy options](#strategy-options), [cRED](#continuous-rotation-data-cred), [output](#output), [how it works](#how-it-works),
[the code, file by file](#the-code-file-by-file), [old versions](#results-from-old-versions).

How to do a refinement, step by step, is in **[docs/refinement_guide.md](docs/refinement_guide.md)**.

## Quick start

1. Install Python 3.10 or later with numpy, scipy, matplotlib, scikit-image and PyCifRW.
   threadpoolctl is optional and makes the calculation faster.
2. Put `felix.cif`, `felix.hkl`, `felix.inp` and, for a refinement, the experimental patterns in a
   folder `DM3_{size}x{size}`, all in one working folder.
3. Go to that folder and run `python <path to Felix>/felixrefine.py`.

To try it, run `python felixrefine.py` in this folder. It has an example, LiNbO<sub>3</sub> along
[1 -1 0]: `felix.cif`, `felix.hkl`, `felix.inp`, and 63 experimental patterns in `DM3_168x168`. Coordinates,
*B* factors of Nb and O, and the convergence angle are refined in about a minute. The result should be a
thickness of 120.3 nm and a figure of merit of 4.0 % in the final simulation. Results are in the folder `LiNbO3`. The
example has `plot = 2`: started from a command line it waits until each graph is closed, use `plot = 0` to avoid this.

`dlacbed_felix.py`, one of the D-LACBED data processing scripts, makes all of these files from the
aligned patterns and a `.cif`.

Keep the working folder outside this one, since git tracks everything in it.

## Input files

| File | What it is |
|---|---|
| `felix.cif` | Starting structure. Any space group and setting. Atoms with the same coordinates share a site; the total occupancy should not be more than 1. For charge refinement add `_atom_site_pv` (valence electrons) and, if known, `_atom_site_kappa` |
| `felix.hkl` | The patterns to calculate, one `[h, k, l]` on each line. One of each set of equivalent patterns is enough. 000 is always included |
| `felix.inp` | Settings, `name = value`. All of them are explained at the top of the file that comes with Felix |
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
| `exchange_sites = [[1, 3]]` | Mode C, cation order: the site of atom 1 and that of atom 3 exchange atoms, and the composition of the crystal stays the same |
| `no_of_ugs`, `ug_list` | Mode A: how many structure factors to refine, or which |
| `auto_beams` | 1 = increase `min_strong_beams` and `min_reflection_pool` at the start until 1.5 times as many make no difference (more than 0.3% as a figure of merit) |
| `map_taper` | Mode A: the changes in the maps fade out over this fraction of the largest refined \|g\| (default 0.4), so that there are no ripples. 0 = a sharp end |
| `ug_max_sigma` | Mode A: only refine structure factors that the patterns can determine to this many volts, e.g. 0.05. The effect of each one is calculated first. 0 = all |
| `thickness_gradient` | Increase of the thickness from the centre to the top and right edges of the patterns, Å. Refined by mode `T` |
| `fix_along_beam` | 1 = don't refine coordinates and *U*<sub>ij</sub> along the beam, which often have no effect in one zone axis |
| `pdf_report` | 1 = write the report (default), 0 = print the details on the screen |

| Check | What it does | Time, compared with one refinement |
|---|---|---|
| `'patterns'` | leaves out a quarter of the patterns, four times | about 0.5 |
| `'model'` | changes the absorption by 10 %, the blur by 0.2 pixels, the table of scattering factors, and the intensity scale | about 1 |
| `'beams'` | 1.5 times as many beams | about 0.2 |
| `'start'` | the whole refinement again, from a different starting point | 1 |
| `'recover'` | the whole refinement again with simulated data, for which the answer is known | 1 |
| `'profile'` | keeps one variable at four other values and refines the rest | about 0.5 |

## Continuous rotation data, cRED

For 3D electron diffraction data that were processed with [PETS2](http://pets.fzu.cz/). The structure is refined
against the integrated intensities, with the same Bloch-wave calculation, scattering factors, absorption, refine
modes (A, B, C, D, E, F, G, I, J, K) and stages as for D-LACBED patterns. Put these in a folder and run
`felixrefine.py` there; `felix.hkl` and images are not needed.

* `felix.cif`, with the same unit cell axes as in PETS
* `felix.inp`, with `cred_file` and the other settings below
* the `.cif_pets` file, which has the orientation matrix and the angle of each frame
* the file with the rocking curves, `reflprofiles_*.dat`. Without it the intensities in the `.cif_pets` file are
  used, for each reflection the virtual frame that has it closest to the middle

| Setting | Meaning |
|---|---|
| `cred_file` | Name of the `.cif_pets` file. This is what switches cRED on |
| `cred_profiles` | Name of the file with rocking curves |
| `cred_frames` | Name of the detector frames, e.g. `'frames/*.tif'`. Felix then measures the rocking curves itself, see below. Default `''`, use those of PETS |
| `pixel_size` | With `cred_frames`: size of a pixel in 1/Å, `aperpixel` in the `.pts` file of PETS. It is refined, but has to be right within a few % |
| `beam_centre` | With `cred_frames`: position (x, y) of the direct beam in pixels. Default (0, 0) = find the brightest spot. Needed if there is a beam stop |
| `spot_radius` | With `cred_frames`: radius of the spots in pixels. Default 0 = find it |
| `cred_resolution` | With `cred_frames`: largest \|g\| to measure, 1/Å. Default 0 = the same as in the PETS data |
| `cred_signal` | With `cred_frames`: smallest intensity to use, relative to its error, default 10 |
| `orientation_window` | Half the width, in frames, of the rolling window that is used to correct the orientation, default 25. 0 = one correction for all frames |
| `g_limit`, `min_strong_beams` | The beams: largest \|g\| in 1/Å (0 = 3.0), and how many are included fully in each group of 4 frames |
| `thickness_spread` | Standard deviation of the thickness, relative. A value above 0 is a starting value and is refined. Default 0, the same thickness everywhere |
| `beam_spread` | Angular spread of the beam: half width at half maximum of a Lorentzian, in degrees. A value above 0, e.g. 0.02, is a starting value and is refined. Default 0, a parallel beam. Takes about 9 times longer |
| `scale_points` | The scale of the simulation is linear between this number of points in the rotation, for an illuminated volume that changes. Default 1 = constant |
| `cred_error` | Relative error of an intensity, in addition to the sigma of PETS, default 0.05 |
| `fit_frames` | 1 = compare every frame of each rocking curve. Default 0, only integrated intensities |
| `frame_error` | With `fit_frames`: error of each frame, relative to the maximum of its curve, default 0.03 |
| `position_error` | With `fit_frames`: error of the position of a curve, in degrees of rotation, default 0.01 |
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

The checks in `checks` and the refine modes H, T, O and X are only for D-LACBED patterns.

## Output

In `output_folder`, in a folder with the name of the material:

* `*_report.pdf`: the result with uncertainties, warnings, the improvement of each stage, the match
  of each pattern, correlations, checks, all patterns compared with experiment, the patterns that
  determine each variable, and the settings used
* `*_log.txt`: everything that is printed on the screen, written as it happens. After each cycle it has the
  figure of merit, the improvement, the thickness, and the value, uncertainty and change of each variable
* `*_thickness.png` and `.txt`: figure of merit against thickness for the refined structure, for every
  pattern and the average. The report has this graph too, and the one from before the refinement
* `*_refined.cif`: the refined structure, which can be used as the next `felix.cif`
* mode A: `*_structure_factors.txt`, and four maps of the potential in the unit cell, `*.xplor`, which
  [VESTA](https://jp-minerals.org/vesta/en/) can read: refined − model, refined − neutral atoms, model − neutral
  atoms. The report has the same maps, projected along the beam
* a folder of simulated patterns, `.bin` (float64) and `.png`

`plot = 1` also shows graphs on the screen, `plot = 2` more of them. `write_flag = 1` prints more details.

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
6. **Refinement** is Levenberg–Marquardt least squares for all variables, the
   thickness and the distortion together. The derivatives need one simulation for each variable,
   and are corrected after each step (Broyden) rather than calculated again.
7. **Uncertainties** come from the scatter between patterns. Neighbouring pixels are not independent
   measurements, so counting pixels would make the uncertainties far too small.

## The code, file by file

Every function is listed. `python -m pytest test_felix.py` checks that this list is complete.

| File | Contents |
|---|---|
| `felixrefine.py` | The main program |
| `pylix_modules/pylix.py` | Files, crystallography, scattering factors, structure factors |
| `pylix_modules/simulate.py` | Simulation, comparison with experiment, refinement, plots |
| `pylix_modules/strategy.py` | Choice of variables, stages, test of the indices, checks |
| `pylix_modules/cred.py` | Continuous rotation data: orientation, simulation, refinement |
| `pylix_modules/frames.py` | Rocking curves from the detector frames of cRED data |
| `pylix_modules/potential.py` | Refined structure factors, maps of the potential and electron density |
| `pylix_modules/report.py` | The report |
| `pylix_modules/pylix_class.py` | The classes that hold the data |
| `pylix_modules/pylix_dicts.py` | Tables: elements, scattering factors, space groups, step sizes (`delta`) |
| `pylix_modules/Wyckoff.csv` | Wyckoff positions. An unchanged file from [spglib](https://github.com/spglib/spglib), licence in `Wyckoff_LICENSE.txt` |
| `felix.cif`, `felix.hkl`, `felix.inp` | Input for the example, LiNbO<sub>3</sub>. `felix.inp` explains all settings |
| `DM3_168x168/` | Experimental patterns for the example |
| `docs/refinement_guide.md` | How to do a refinement |
| `combine_results.py` | `python combine_results.py folder1 folder2 ...` compares the structures from several refinements, and tests if they agree, before they are combined |
| `test_felix.py` | Tests, `python -m pytest test_felix.py`, about 3 minutes |
| `test_cred.py` | Tests for cRED data, `python -m pytest test_cred.py`, about 1 minute |

### `felixrefine.py`

The main program. It reads the input, then does one of
* a simulation (`refine_mode = 'S'`)
* a test of the number of beams (`'O'`) or a correlation analysis (`'X'`)
* a refinement: first simulation, indices, stages, checks, final simulation, report

| Function | What it does |
|---|---|
| `first_values` | Cif numbers are (value, uncertainty), we only use the value |
| `read_crystal` | Reads felix.cif into xtal (unit cell, symmetry) and basis (atoms) |
| `displacement_parameters` | Thermal displacement parameters. We use the tensor U\_ij for all atoms, basis.u\_aniso. (Needs the reference frames.) |
| `find_shared_sites` | Atoms within 0.05 Angstroms of each other (partial occupancy) share a site and get the same number in basis.mult\_occ |
| `read_inputs` | Reads felix.cif, felix.hkl and felix.inp from a folder and prepares everything for a simulation |
| `Log` | Everything that is printed also goes to \*\_log.txt, next to the results, as it happens |

### `pylix_modules/pylix.py`

Calculations that do not depend on the experiment.

**Input files**

| Function | What it does |
|---|---|
| `read_inp_file` | Reads in the file felix.inp and assigns values based on text labels |
| `read_hkl_file` | Reads in the file felix.hkl and returns the list of reflexions to output |
| `extract_cif_parameter` | Divides a value with uncertainty, 8.6754(3), into two numbers |
| `read_cif` | Reads the items that Felix uses from a .cif into a dictionary |

**Space groups and symmetry operations**

| Function | What it does |
|---|---|
| `symop_convert` | Converts symmetry operations such as '-y+1/2, x, z+0.25' to a matrix and a vector |
| `operation` | Symmetry operation as a 4x4 matrix |
| `close_group` | All the operations that can be made by combining the given ones, without lattice translations [n, 4, 4] |
| `same_group` | True if two sets of operations are the same |
| `change_axes` | A space group with other unit cell axes, given by the columns of axes in terms of the old ones |
| `hall_operations` | The operations for a Hall symbol, which defines the setting and the origin as well as the space group |
| `space_group_settings` | Names of the settings of all space groups: a dictionary, with a list of (number, Hall symbol, axes, choice) for each name |
| `tidy_symbol` | Different ways of writing a Hermann-Mauguin symbol |
| `cell_metric` | Dot products of the unit cell vectors, angles in radians |
| `fits_cell` | True if the operations do not change the unit cell |
| `find_symmetry` | Finds the space group and its operations: xtal.space\_group, space\_group\_number, symmetry\_matrix and symmetry\_vector |

**Wyckoff positions and output .cif**

| Function | What it does |
|---|---|
| `site_multiplicity` | Number of equivalent positions in the unit cell |
| `wyckoff_table` | Wyckoff positions from Wyckoff.csv, which is part of spglib (see Wyckoff\_LICENSE.txt) |
| `operation_set` | Symmetry operations as a set, to look them up in a dictionary |
| `wyckoff_letters` | The Wyckoff letter of each position, or '?' if it is not known |
| `xyz_string` | A symmetry operation as text, x+1/2,-y,z |
| `with_uncertainty` | A number as in a .cif, 0.2755(4), or without a known uncertainty |
| `write_cif` | Writes the refined structure. Refinement does not change the symmetry of a site, so the Wyckoff symbols are those of the starting structure |

**What symmetry allows to change**

| Function | What it does |
|---|---|
| `cell_constraints` | Which lattice parameters are the same, or fixed, because of the symmetry |
| `unique_atom_positions` | Fills the unit cell by applying the symmetry operations to the basis |
| `isotropic_u` | The tensor U\_ij (.cif convention) of an isotropic displacement u\_iso |
| `equivalent_b` | Equivalent isotropic B for a set of tensors U\_ij, size [n, 3, 3] |
| `row_reduce` | Reduced row echelon form without empty rows, and the pivot columns |
| `site_symmetry` | Rotation matrices of the operations that leave a position unchanged |
| `allowed_moves` | The directions in which an atom can move without changing its site symmetry, as unit vectors in fractional coordinates |
| `allowed_u` | Independent anisotropic displacement parameters for the site symmetry |

**Geometry and structure factors**

| Function | What it does |
|---|---|
| `reference_frames` | The orthogonal, crystal and microscope reference frames, and the reciprocal lattice |
| `update_coordinates` | Positions and displacement tensors of all atoms in the microscope frame |
| `hkl_make` | Makes the beam pool: reflections allowed by the lattice centring that are close to the Bragg condition, in order of \|g\| |
| `structure_factors` | Sum of the scattering factors of all atoms in the unit cell, in Angstroms, for a list of indices [n, 3]: the elastic and the absorptive part |
| `Fg_matrix` | Makes the matrix of structure factors U[g-h] for all pairs of beams in the pool, bloch.ug\_matrix, size [n\_hkl, n\_hkl] |
| `deviation_parameter` | Deviation parameters (K^2 - \|K+g\|^2)/2K for all pixels of a pattern of n\_pix x n\_pix, bloch.s\_g, size [n\_pix, n\_pix, n\_hkl], and the wave vector of each pixel |

**Atomic scattering factors**

| Function | What it does |
|---|---|
| `scattering_factor` | Electron scattering factor of basis atom i for a 1D array of \|g\| |
| `f_kirkland` | Atomic scattering factor of Kirkland, *Advanced Computing in Electron Microscopy*, 2nd ed., Appendix C |
| `f_doyle_turner` | Atomic scattering factor of Doyle & Turner |
| `f_lobato` | Atomic scattering factor of Lobato & van Dyck, Acta Cryst. A70, 636 (2014) |
| `f_peng` | Atomic scattering factor of Peng, Micron 30, 625 (1999) |
| `electron_configuration` | Shells and numbers of electrons of a neutral atom |
| `core_valence` | Divides the electrons of an atom into core and valence shells |
| `orb` | The core and valence orbitals of an element, for the kappa formalism |
| `slater` | Coefficients of an orbital as a sum of Slater-type functions, from Coppens et al. or Bunge et al., and Koga et al. for atoms heavier than Xe |
| `heavy_atom` | Orbitals and numbers of electrons of the atoms Cs to Lr, from the tables of Koga et al. |
| `shell_density` | Radial electron density of a set of orbitals; r in Bohr radii |
| `shell_factor` | X-ray scattering factor of a set of orbitals; q in 1/Bohr radius |
| `electron_density` | Sets up the core and valence populations pc and pv, and the radial electron densities of both for plotting (electrons per A^3, r in A) |
| `f_kappa` | Electron scattering factor in the kappa formalism: the X-ray scattering factors of core and valence shells (analytical integrals of the Slater-type functions), converted with the Mott-Bethe formula |

**Absorption**

| Function | What it does |
|---|---|
| `four_gauss` | Sum of four Gaussians and a constant, one entry of the table of Thomas |
| `f_thomas` | Absorptive scattering factors f'(s, B) of Bird & King, from the table of Thomas, interpolated in B and scaled to electron velocity v |

**Other files**

| Function | What it does |
|---|---|
| `read_mask` | Loads images in the Masks folder into cbed.lacbed\_mask\_i (files 0\_) and cbed.lacbed\_mask\_j (files 1\_), size [n\_correlations, d, d, n\_out] |
| `read_dm3` | Reads a .dm3 file, finds tags (ignores their structure and content), and extracts image data |
| `get_git` | The version of the code, the git commit |
| `hkl_string` | Indices as in the file names, e.g. +1-1+0 |

### `pylix_modules/simulate.py`

The simulation, everything needed to compare it with experiment, and the least squares.

**Simulation**

| Function | What it does |
|---|---|
| `propagate` | Diffracted intensities, for all pixels and all thicknesses at once |
| `tile_numbers` | The part of the pattern that each pixel belongs to [n\_pix\*\*2] |
| `choose_beams` | Chooses the strong beams for each part of the pattern, a list bloch.strong\_beam\_indices |
| `pixel_positions` | Up and right of each pixel of a pattern, -1 to 1 between the edges |
| `beam_symmetries` | Crystal symmetry operations that change neither the beam direction nor the surface normal |
| `pattern_symmetry` | Symmetry of the patterns, so that only some of the pixels are calculated |
| `prepare_crystal` | Everything that does not depend on the pattern: the wave vector, reference frames and atoms of the unit cell |
| `simulate` | Calculates cbed.lacbed\_sim [n\_thickness, n\_pix, n\_pix, n\_out] for the current values in xtal, basis and rc |

**Experimental patterns**

| Function | What it does |
|---|---|
| `find_experiment` | Looks for the folder DM3\_{size}x{size} with the experimental patterns |
| `load_experiment` | Reads the experimental patterns, matching the indices in the file names with the simulated patterns |
| `turned_indices` | Indices of vectors g [n, 3] turned in the plane by a 2x2 matrix |
| `noise_level` | Standard deviation of the noise of one pattern, for pixels ok |
| `bin_images` | Averages n x n pixels; images [size, size, ...] |
| `prepare_experiment` | Bins the experiment and finds the pixels to compare, cbed.valid |

**Distortion**

| Function | What it does |
|---|---|
| `set_background` | The terms of the smooth background that is left free in each pattern (`background_order`) |
| `without_background` | The part of a pattern that a smooth background can't describe |
| `set_distortion_terms` | Terms of a smooth distortion that is the same for all patterns |
| `displacement` | Displacement (rows, columns) of pattern j in unbinned pixels |
| `move` | The image at positions displaced by u (rows, columns), in pixels |
| `distortion_cost` | Penalty for distortion. A root mean square displacement equal to rc.distortion\_sigma (pixels) adds 1% to the figure of merit |

**Comparison of two sets of patterns**

| Function | What it does |
|---|---|
| `zncc` | Zero-mean normalised cross correlation of two sets of images, both [pix\_x, pix\_y, n], using only valid pixels |
| `one_scale` | The scale A of the simulation, the same for all patterns, that gives the best match with experiment, A\*sim + background (one for each pattern) |
| `mismatch` | Figure of merit of each pattern, 0 = perfect |
| `dotc` | As zncc, but the mean is not subtracted |
| `best_shift` | The shift (rows, columns) of a simulated image, up to +/- limit pixels in each direction, that gives the best correlation with experiment |
| `blur` | Gaussian blur of a set of images [..., pix\_x, pix\_y, n] |
| `total_blur` | Radius of the blur in binned pixels, with the average over a binned pixel |
| `blur_derivative` | dI/d(blur\_radius), from the diffusion equation, without a simulation |
| `fit_blur` | The best blur to start with, for image\_processing 2 |

**Comparison with experiment**

| Function | What it does |
|---|---|
| `processed_simulation` | Simulated patterns at thickness index t (or all), blurred |
| `apply_distortion` | Moves all patterns of a simulation to match the experiment |
| `normal_equations` | Least-squares equations for the parameters and the distortion |
| `fit_distortion` | Finds the smooth distortion, common to all patterns, that gives the best match with the simulation, including the penalty |
| `figure_of_merit` | Compares cbed.lacbed\_sim [n\_thickness, pix\_x, pix\_y, n\_out] with experiment and returns a figure of merit, 0 = perfect, for the best thickness (rc.best\_t) |
| `edges` | Size of the gradient for a set of images [pix\_x, pix\_y, n] |

**Variables**

| Function | What it does |
|---|---|
| `variable_message` | Text that describes a type of variable |
| `print_values` | The variables, with their uncertainty and change since the last cycle |
| `print_current_var` | Prints a variable, with its uncertainty if there is one |
| `variable_check` | Keeps variable x of type t within its limits. Returns the value, and False if it had to be changed |
| `within_limits` | The nearest allowed values, including the total occupancy of a site |
| `same_b_iso` | The atoms that have the same B as another one |
| `update_variables` | Puts the values in rc.refined\_variable into xtal, basis and rc |

**Refinement**

| Function | What it does |
|---|---|
| `sim_fom` | Simulation and figure of merit for an array of variables |
| `refine` | One refinement of the variables in rc, ending with a simulation at the best point without binning |
| `start_refinement` | Prepares the experiment and clears the record of the refinement |
| `compare_thickness` | Figure of merit of every pattern against thickness, for the refined structure and the thicknesses in scan (20 nm on each side of the refined one if there are fewer than four) |
| `final_simulation` | Simulation of the refined structure with all pixels, for the refined thickness and the values in scan that are close to it |

**Least squares**

| Function | What it does |
|---|---|
| `simulate_at` | Processed simulations at one point, for t and one step on each side |
| `find_derivatives` | Derivatives of the patterns for all variables, one simulation for each |
| `easy_derivatives` | DI/dt from simulations for three thicknesses, and from this the derivatives for the thickness gradient, which need no simulations of their own |
| `correct_derivatives` | Broyden's method: changes the derivatives as little as possible to agree with the change of the simulation that a step gave. scale has a typical change of each variable and of the thickness, here their uncertainties |
| `misfit` | Figure of merit including the penalty for a distortion with coefficients shape, the simulation after the distortion, and the figure of merit of each pattern |
| `equations` | `normal_equations` for the variables, thickness and distortion, with the penalty |
| `pattern_parts` | Numbers of the parts of a pattern that count as separate measurements for the uncertainties, None = whole patterns |
| `limited_step` | Least-squares step from the values in start. A variable at its limit that wants to go further is fixed and the others are calculated again without it |
| `better_stretch` | The factor for the length of the next step. Least squares does not know the second derivatives of the patterns |
| `refine_together` | Refines all variables, the thickness and the distortion together by least squares (Levenberg-Marquardt) on the difference between simulation and experiment, see normal\_equations |
| `undetermined` | Variables that the derivatives say nothing about: the uncertainty is more than the largest step |
| `quick_refit` | Finds the best values again after something in the model or the data has changed a little, starting from the refined ones and using their derivatives |
| `specific_changes` | The part of the change of the patterns, dI/dp, that is specific to each variable: what is left when everything that can be imitated by the other variables, thickness and distortion has been taken away |

**Number of beams, and correlation analysis**

| Function | What it does |
|---|---|
| `optimise_pool` | Simulations with decreasing numbers of strong beams, compared with the largest number, to help choose min\_strong\_beams for a refinement |
| `correlations` | Changes each variable and gives the correlation of the changes in each LACBED pattern |
| `remove_outliers` | Replaces pixels that differ from a median filtered image by more than 100 times the median difference |
| `save_masks` | Saves weighting masks, mask\_i (0\_) and mask\_j (1\_) |

**Output files**

| Function | What it does |
|---|---|
| `output_names` | Name of the material for files, and the folder for the results |
| `save_LACBED` | Saves LACBED patterns as .bin (float64) and .png, in a folder for the material with one for each thickness |
| `save_structure` | The refined structure as a .cif, next to the patterns |

**Plots**

| Function | What it does |
|---|---|
| `finish_plot` | Common layout for graphs |
| `show_image` | Images with negative values are cyan/orange, zero is black |
| `print_montage` | Images [pix\_x, pix\_y, n], labelled with their indices |
| `print_LACBED` | All patterns in a montage: 0 = simulation, 1 = experiment, 2 = difference, 3 = specific changes |
| `variable_label` | Name of variable i for graphs and text |
| `print_sig_pattern` | Signature (dI/dp) of variable i, pattern j |
| `plot_unit_cell` | Drawing of the unit cell seen along the beam |
| `plot_beam_pool` | The beam pool, coloured by Laue zone; strong beams are larger |
| `draw_thickness` | Figure of merit against thickness, a line for each pattern and red points for the average. scan: thickness, figure of merit [n\_thickness, n\_out] |
| `plot_thickness` | Window with draw\_thickness, for the last simulation if there is no scan |
| `plot_progress` | Figure of merit after each cycle |
| `plot_charge_density` | Radial electron density of the core and valence shells |
| `plot_f_e` | Electron scattering factors |
| `plot_f_x` | Utility subroutine to plot x-ray scattering factors |
| `plot_correlation` | Correlations between variables for each reflection, as a coloured table |

### `pylix_modules/strategy.py`

The order of a refinement and how far the answer can be trusted. Nothing here depends on the material. The dictionary `CHECKS` has the names used in `felix.inp`.

**Variables**

| Function | What it does |
|---|---|
| `select_groups` | Mode A: finds the effect of each structure factor on the patterns and its expected uncertainty, and leaves out those that can't be determined (`ug_max_sigma`, three times less for those without a pattern) |
| `measured_groups` | Mode A: a warning for structure factors without a pattern of their own |
| `enough_beams` | Compares the starting simulation with one that has 1.5 times as many beams, and gives a warning if they are different, or uses more (`auto_beams`) |
| `find_exchange` | For cation order: two sites with the same elements, which exchange atoms while the composition stays the same (`exchange_sites`) |
| `set_up_variables` | Makes the list of variables for a refine mode: values, types, step sizes, and how each atom may move |
| `along_beam` | True if the direction v (fractional coordinates) is that of the beam |
| `vibrates_in_plane` | False if this component of U\_ij only changes the vibration along the beam |
| `warn` | Prints a warning and keeps it for the report |

**Symmetry and indices**

| Function | What it does |
|---|---|
| `compare_symmetry` | The symmetry of the calculated patterns (from felix.cif, the beam direction and the surface normal) should be the same as that found in the data |
| `possible_indexing` | The other ways to index the patterns: symmetry operations of the lattice that the crystal does not have |
| `paired_difference` | Mean of first - second (figures of merit of each pattern) and its standard error from the scatter between patterns |
| `test_indexing` | Compares the starting simulation with the experiment for each possible way to index the patterns, and uses the best if it is clearly better |

**Stages**

| Function | What it does |
|---|---|
| `Stage` | The result of one refinement |
| `variable_names` | Short names for all the variables, and keys that identify them in different stages: (type, atom, number) |
| `run_stages` | Refines the modes in rc.refine\_stages one after the other, or just rc.refine\_mode |
| `limits` | Warnings about the values of the variables after the last stage |

**Checks**

| Function | What it does |
|---|---|
| `unchanged` | Everything has its old value again afterwards |
| `more_beams` | Uses a larger pool and more strong beams |
| `simulated_data` | Makes experimental data from the refined structure: more beams, the same noise, background, distortion and missing pixels as the real data |
| `away` | A different starting point: every variable 5 sigma (at least a tenth of the usual step) from the refined value, up or down, and 3 nm of thickness |
| `full_refit` | A complete refinement from other values |
| `check_patterns` | Leaves out a quarter of the patterns in turn |
| `check_model` | Changes what is assumed to be known: absorption, blur, tables, scale |
| `check_beams` | 1.5 times as many beams |
| `check_start` | The whole refinement again, from a different starting point |
| `check_recover` | Simulated data, with known values (the refined ones), refined from a different starting point |
| `check_profile` | Keeps one variable at different values while the others are refined |
| `keep_result` | The values after the last stage, to compare the checks with |
| `run_checks` | Does the checks in rc.checks after the last stage |
| `judge` | Warnings that follow from the checks |

### `pylix_modules/frames.py`

Rocking curves from detector frames, with the unit cell and orientation of PETS.

| Function | What it does |
|---|---|
| `Frames` | The detector frames as a sequence of arrays |
| `each` | Applies a function to all items, in parallel |
| `Geometry` | Position on the detector of a g-vector |
| `direct_beam` | Centre of the brightest spot |
| `spot_centres` | Centroids of the spots near calculated positions |
| `find_geometry` | Finds the direction of the rotation axis, and refines the geometry |
| `predict` | All reflections that cross the Ewald sphere, and their frames |
| `background` | Background around each spot, without the pixels of other spots |
| `integrate` | Counts of each reflection in each frame, and their errors |
| `neighbours` | Counts of other reflections close to each one |
| `find_radius` | The radius of the spots |
| `write_profiles` | Writes rocking curves in the format of PETS |
| `run` | Everything, called by `cred.load` |

### `pylix_modules/potential.py`

Refinement of structure factors (mode A), and the difference of the potential from that of the model and of neutral atoms.

| Function | What it does |
|---|---|
| `Group` | A reflection and everything that is equivalent by symmetry |
| `find_group` | The equivalents of reflection g. With an operation x' = Rx + t the structure factors are related by V[gR] = exp(2 pi i g.t) V[g], and since the potential is real V[-g] is the conjugate of V[g] |
| `coefficients` | V\_g of the structure in basis, for a list of indices [n, 3], in volts |
| `reflections` | All indices with \|g\| < limit (including 2 pi), without 000, in order of \|g\|. With zone = [u, v, w] only those at right angles to it |
| `unique_groups` | Groups of equivalent reflections that contain the indices in hkl |
| `choose_groups` | The structure factors to refine: rc.ug\_list, or the first rc.no\_of\_ugs in order of \|g\| of those at right angles to the beam |
| `polar_axes` | Directions in which the origin can be anywhere, e.g. c in R3c |
| `fix_origin` | In a polar crystal the whole structure can be moved without any effect, so one phase for each polar direction has to stay as it is |
| `apply_groups` | Replaces the values v of the reflections hkl [n, 3] that are in groups. scale converts volts to the unit of v |
| `independent_atoms` | The same structure with neutral, spherical atoms |
| `compare` | Refined structure factors and those of the model, a list of dictionaries |
| `edge_weight` | The changes of the structure factors fade out at the largest refined \|g\|, to avoid ripples (Gibbs phenomenon) in the maps (`map_taper`) |
| `full_potential` | Structure factors of the whole refined potential, with those of the model up to large \|g\| |
| `all_reflections` | Structure factors for a map, [n, 3] indices and three lists: refined, model and neutral atoms |
| `electron_density` | Structure factors of the electron density, electrons/A^3, for a change v of the potential in volts (Poisson's equation) |
| `projection` | The mean along the beam at the points x, y (Angstroms, microscope frame) of a function with Fourier coefficients v |
| `map_uncertainty` | Standard deviation of the projected difference map from the covariance of the refined amplitudes and phases |
| `write_xplor` | A map of one unit cell with Fourier coefficients v, in the X-PLOR format that VESTA, Chimera, Coot and others read |
| `save_maps` | Saves the table of structure factors and the maps, next to the refined structure |

### `pylix_modules/report.py`

Makes the .pdf. Each page has its own function.

| Function | What it does |
|---|---|
| `Pages` | Text and tables that run from one page to the next |
| `Left` | A word in a table that is on the left of its column |
| `tidy` | Thin grey axes |
| `digits` | Number of decimals for a value with this uncertainty |
| `number` | A value with the decimals that its uncertainty allows |
| `summary` | First page: structure, variables, warnings |
| `result_tables` | The refined variables, the structure, and warnings |
| `px_vector` | A vector of indices as text, [1 -1 0] |
| `stages_page` | What each stage achieved, and the values after each |
| `thickness_page` | Figure of merit against thickness, all patterns and the average |
| `pattern_scales` | Scale of each pattern, experiment/simulation, relative to the mean |
| `patterns_page` | Figure of merit and scale of each pattern, on the reciprocal lattice |
| `matrix_picture` | A table coloured by value, with numbers if there is space |
| `correlation_page` | Correlations between the variables |
| `checks_page` | Results of the checks |
| `compare_pages` | Experiment, simulation and difference of all patterns |
| `specific_pages` | For each variable, the patterns that say most about it |
| `structure_factor_page` | Refined structure factors, compared with the model and neutral atoms |
| `potential_pages` | Maps of the potential along the beam, and of the electron density |
| `distortion_graph` | Size and direction of the distortion that all patterns share |
| `settings_page` | The settings in felix.inp |
| `write_report` | Writes \*\_report.pdf in the folder with the results |

| `cred_summary` | First page for cRED data |
| `cred_orientation_page` | Corrections of the orientation, and what is left |
| `cred_match_page` | Observed and calculated amplitudes, and the worst reflections |
| `cred_curves_page` | Rocking curves, experiment and simulation |
| `curve_order`, `draw_curve` | Order of the reflections, and one graph, for `write_curves` |
| `write_curves` | Writes \*\_rocking_curves.pdf, all rocking curves |
| `cred_thickness_page` | Figure of merit against thickness, for ranges of \|g\| and all reflections |
| `write_cred_report` | Writes \*\_report.pdf for cRED data |

### `pylix_modules/cred.py`

Everything that is different for continuous rotation data. `x` is the rotation axis and the beam travels along −z, as in PETS.

**Input**

| Function | What it does |
|---|---|
| `Rotation` | The data: orientation, angle of each frame, reflections and their intensity in each frame |
| `read_pets` | Reads a .cif\_pets file: unit cell, orientation matrix, wavelength, frames, intensities |
| `read_profiles` | Reads the rocking curves written by PETS2 |
| `bragg_position` | Centroid of a rocking curve, only using the part around the maximum |
| `crystal_orientation` | The rotation from the orthogonal frame of the crystal to that of the microscope at angle 0 |
| `load` | Reads the data named in felix.inp, and measures the frames if there are any |
| `load_pets` | The data as they were integrated by PETS |
| `set_rows` | Puts a list of rocking curves into the data |
| `usable` | True for reflections that were recorded completely |

**Orientation**

| Function | What it does |
|---|---|
| `rotations` | Matrices from the orthogonal frame of the crystal to x, y, z for a list of positions in the rotation |
| `deviation` | Deviation parameters of reflections, each at its own position, and their g-vectors |
| `bragg_error` | Observed Bragg positions compared with the calculated ones, in degrees and in frames |
| `robust_fit` | Least squares in which differences much larger than the others count less |
| `refine_orientation` | Corrects the orientation by least squares: one correction for all frames, then a rolling window |
| `check_orientation` | The error for reflections that were not used |
| `find_orientation` | `refine_orientation`, and prints how good it is |
| `crossing_speed` | How directly each reflection crosses the Ewald sphere |

**Simulation**

| Function | What it does |
|---|---|
| `structure_table` | U\_g / K for a list of indices, the elastic and absorptive part |
| `Block` | A few frames that share a list of beams |
| `index_code` | One number for each triple of indices |
| `index_table` | The different indices in a list of arrays |
| `choose_beams` | The beams for each few frames of the rotation, chosen once |
| `make_table` | The structure factors that are needed, and where each block finds them |
| `propagate` | As sim.propagate, for several blocks at once |
| `simulate` | Intensity of each reflection in each frame, averaged over the range of angles |

**Refinement**

| Function | What it does |
|---|---|
| `Comparison` | Integrated intensities, their weights and the scale of the simulation, R factors, least-squares equations |
| `beam_tilts` | Tilts that represent the angular spread of the beam |
| `tilt_weights` | Their weights for a Lorentzian, and the derivatives for its width |
| `tilt_sums` | Integrated intensities for each tilt |
| `spread_sums` | Integrated intensities averaged over the directions of the beam |
| `find_width` | The best angular width of the beam, from one simulation |
| `FrameComparison` | The same for every frame of the rocking curves, with errors that the frames of a curve have in common |
| `comparison` | One of these two |
| `slopes` | Derivative of the curves for the frame number |
| `blur_matrix` | Changes simulated curves into those of a crystal with a range of orientations, including a bent part |
| `blurred_rows` | The curves after this |
| `path_ratio` | How much a tilt at right angles to the rotation axis moves each curve |
| `align` | The blur, and a better orientation from complete curves |
| `integrated` | Sums over the frames, if single frames are fitted |
| `spread_thickness` | Thicknesses and their weights for a crystal that is not flat |
| `simulate_at` | Integrated intensities for a set of variables, and the derivatives for thickness, its spread and the width of the beam |
| `equivalents` | A number for each group of reflections equivalent by symmetry |
| `uncertainty` | Covariance of the parameters from the scatter between groups of equivalent reflections |
| `scan_thickness` | Misfit of each reflection for a list of thicknesses |
| `start_refinement` | Clears the record of the refinement, and finds the best thickness |
| `refine` | Refines all variables, the thickness, its spread and the angular width of the beam together by least squares |
| `check_beams` | Compares the simulation with one that has at least twice as many beams |

**Results**

| Function | What it does |
|---|---|
| `blurred` | Simulated rocking curves with the width that experimental ones have |
| `fit_curves` | Finds the width of the rocking curves |
| `save` | Tables of the reflections, the orientation of each frame, and the rocking curves |
| `run` | Everything for a cRED data set, called by the main program |

### `pylix_modules/pylix_class.py`

The classes that are passed between the functions, usually as `(xtal, basis, cell, hkl, bloch, cbed, rc)`.

| Class | What it holds |
|---|---|
| `RunControl` | `rc`: all settings in `felix.inp`, with their default values, and the state of the refinement |
| `Bloch` | `bloch`: beam pool, structure factors and deviation parameters |
| `Cbed` | `cbed`: simulated and experimental patterns |
| `Cif` | What was read from felix.cif, one attribute for each item |
| `Crystal` | `xtal`: unit cell, space group and reference frames |
| `Basis` | `basis`: the atoms in the .cif |
| `Cell` | `cell`: all atoms in the unit cell |
| `Hkl` | `hkl`: the list in `felix.hkl` |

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
