# The code, file by file

Every function is listed. `python -m pytest test_felix.py` checks that this list is complete.

| File | Contents |
|---|---|
| `felixrefine.py` | The main program |
| `pylix_modules/pylix.py` | Files, crystallography, scattering factors, structure factors |
| `pylix_modules/simulate.py` | Simulation, comparison with experiment, refinement, plots |
| `pylix_modules/strategy.py` | Choice of variables, stages, test of the indices, checks |
| `pylix_modules/joint.py` | Several data sets, refined together |
| `pylix_modules/cred.py` | Continuous rotation data: orientation, simulation, refinement |
| `pylix_modules/frames.py` | Rocking curves from the detector frames of cRED data |
| `pylix_modules/ecp.py` | Electron channelling patterns |
| `pylix_modules/potential.py` | Refined structure factors, maps of the potential and electron density |
| `pylix_modules/report.py` | The report |
| `pylix_modules/pylix_class.py` | The classes that hold the data |
| `pylix_modules/pylix_dicts.py` | Tables: elements, scattering factors, space groups, step sizes (`delta`) |
| `pylix_modules/Wyckoff.csv` | Wyckoff positions. An unchanged file from [spglib](https://github.com/spglib/spglib), licence in `Wyckoff_LICENSE.txt` |
| `felix.cif`, `felix.hkl`, `felix.inp` | Input for the example, LiNbO<sub>3</sub>. `felix.inp` explains all settings |
| `DM3_168x168/` | Experimental patterns for the example |
| `examples/` | Short input files for D-LACBED, cRED and ECCI, with data for cRED |
| `docs/reference.md` | Settings, output and method |
| `docs/refinement_guide.md` | How to do it, step by step |
| `docs/code.md` | This file |
| `combine_results.py` | `python combine_results.py folder1 folder2 ...` compares the structures from several refinements, and tests if they agree, before they are combined |
| `test_felix.py` | Tests, `python -m pytest test_felix.py`, about 3 minutes |
| `test_joint.py` | Tests for several sets of LACBED patterns, `python -m pytest test_joint.py`, about 2 minutes |
| `test_cred.py` | Tests for cRED data, `python -m pytest test_cred.py`, about 3 minutes |
| `test_ecp.py` | Tests for channelling patterns, `python -m pytest test_ecp.py`, about 1 minute |

## `felixrefine.py`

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

## `pylix_modules/pylix.py`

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
| `electron_wavelength` | Wavelength in a vacuum, from the voltage |
| `formula_sum` | Formula, number of formula units in the cell and formula weight, from the atoms |
| `crystal_system` | Name of the crystal system of a space group |
| `refinement_details` | How the structure was refined, in words, for the .cif |
| `vector_text`, `text_field` | A direction, and a long text, for the .cif |
| `write_cif` | Writes the refined structure, with what is needed to publish it. Refinement does not change the symmetry of a site, so the Wyckoff symbols are those of the starting structure |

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
| `right_angles` | Independent unit vectors for the same moves, at right angles in fractional coordinates |
| `allowed_u` | Independent anisotropic displacement parameters for the site symmetry |

**Geometry and structure factors**

| Function | What it does |
|---|---|
| `reference_frames` | The orthogonal, crystal and microscope reference frames, and the reciprocal lattice |
| `update_coordinates` | Positions and displacement tensors of all atoms in the microscope frame |
| `hkl_make` | Makes the beam pool: reflections allowed by the lattice centring that are close to the Bragg condition, in order of \|g\| |
| `plane_wave` | exp(-2πi hkl·r) for a list of indices |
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
| `shell_factor_table` | The same, remembered for the next atom of the same kind |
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
| `read_dm3` | Reads a .dm3 file, finds tags (ignores their structure and content), and extracts image data |
| `get_git` | The version of the code, the git commit |
| `hkl_string` | Indices as in the file names, e.g. +1-1+0 |

## `pylix_modules/simulate.py`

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
| `effective_potential` | The potential between the strong beams of one part of the pattern, with the weak beams as a perturbation |
| `intensities_at` | Intensities at any beam directions, each with the beams that `simulate` uses in that part of the pattern |
| `prepare_beams` | The pool, structure factors and strong beams, without a simulation |
| `set_thickness` | The list of thicknesses to try |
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

**Variables**

| Function | What it does |
|---|---|
| `own_types` | Types of the variables that are different for each data set |
| `variable_message` | Text that describes a type of variable |
| `print_values` | The variables, with their uncertainty and change since the last cycle |
| `print_current_var` | Prints a variable, with its uncertainty if there is one |
| `variable_check` | Keeps variable x of type t within its limits. Returns the value, and False if it had to be changed |
| `within_limits` | The nearest allowed values, including the total occupancy of a site |
| `same_b_iso` | The atoms that have the same B as another one |
| `group_charge` | Charge of a group of atoms, or the scale of its charges, for `charge_groups` |
| `group_name` | Name of such a variable |
| `update_variables` | Puts the values in rc.refined\_variable into xtal, basis and rc |

**Refinement**

| Function | What it does |
|---|---|
| `sim_fom` | Simulation and figure of merit for an array of variables |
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
| `Shares` | The weights of several data sets, from their misfit |
| `PatternSet` | One set of patterns in `refine_together`, with its own thickness, distortion and simulations |
| `all_equations` | Least-squares equations of several sets of patterns together |
| `refine_together` | Refines all variables, the thickness and the distortion together by least squares (Levenberg-Marquardt) on the difference between simulation and experiment, see normal\_equations |
| `undetermined` | Variables that the derivatives say nothing about: the uncertainty is more than the largest step |
| `quick_refit` | Finds the best values again after something in the model or the data has changed a little, starting from the refined ones and using their derivatives |
| `specific_changes` | The part of the change of the patterns, dI/dp, that is specific to each variable: what is left when everything that can be imitated by the other variables, thickness and distortion has been taken away |

**Number of beams, and correlation analysis**

| Function | What it does |
|---|---|
| `optimise_pool` | Simulations with decreasing numbers of strong beams, compared with the largest number, to help choose min\_strong\_beams for a refinement |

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
| `plot_unit_cell` | Drawing of the unit cell seen along the beam |
| `plot_beam_pool` | The beam pool, coloured by Laue zone; strong beams are larger |
| `draw_thickness` | Figure of merit against thickness, a line for each pattern and red points for the average. scan: thickness, figure of merit [n\_thickness, n\_out] |
| `plot_thickness` | Window with draw\_thickness, for the last simulation if there is no scan |
| `plot_progress` | Figure of merit after each cycle |
| `plot_charge_density` | Radial electron density of the core and valence shells |
| `plot_f_e` | Electron scattering factors |
| `plot_f_x` | Utility subroutine to plot x-ray scattering factors |

## `pylix_modules/strategy.py`

The order of a refinement and how far the answer can be trusted. Nothing here depends on the material. The dictionary `CHECKS` has the names used in `felix.inp`.

**Variables**

| Function | What it does |
|---|---|
| `select_groups` | Mode A: finds the effect of each structure factor on the patterns and its expected uncertainty, and leaves out those that can't be determined (`ug_max_sigma`, three times less for those without a pattern) |
| `measured_groups` | Mode A: a warning for structure factors without a pattern of their own |
| `enough_beams` | Compares the starting simulation with one that has 1.5 times as many beams, and gives a warning if they are different, or uses more (`auto_beams`) |
| `two_fold_test` | After the last simulation: does each pattern have a 2-fold axis about its centre, and does it change with 1.5 times as many beams? Gives a warning if there are too few beams |
| `find_exchange` | For cation order: two sites with the same elements, which exchange atoms while the composition stays the same (`exchange_sites`) |
| `set_up_variables` | Makes the list of variables for a refine mode: values, types, step sizes, and how each atom may move |
| `charge_weights` | The groups of atoms in `charge_groups`, and which of them balances the others |
| `atom_charges` | Charges of all atoms and groups, with their uncertainties |
| `moves_across_beam`, `u_across_beam` | Leave out the coordinates and U\_ij along the beam, also when that is a combination such as *x* + *y* (beam along [110]) |
| `seen_across_beam` | The linear algebra for these two |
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

## `pylix_modules/frames.py`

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

## `pylix_modules/potential.py`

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

## `pylix_modules/report.py`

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

| `cred_mosaic_rows` | Mosaic and bending, for the table on the first page |
| `cred_summary` | First page for cRED data |
| `joint_summary` | First page for several sets of LACBED patterns that were refined together |
| `pattern_report` | The pages about one set of LACBED patterns |
| `cred_joint_summary` | First page for several data sets that were refined together |
| `cred_orientation_page` | Corrections of the orientation, and what is left |
| `cred_match_page` | Observed and calculated amplitudes, and the worst reflections |
| `cred_curves_page` | Rocking curves, experiment and simulation |
| `curve_order`, `draw_curve` | Order of the reflections, and one graph, for `write_curves` |
| `write_curves` | Writes \*\_rocking_curves.pdf, all rocking curves |
| `cred_thickness_page` | Figure of merit against thickness, for ranges of \|g\| and all reflections |
| `write_cred_report` | Writes \*\_report.pdf for cRED data |

## `pylix_modules/figures.py`

Figures for publication, from the last simulation.

| Function | |
|---|---|
| `index_label` | Indices with bars |
| `with_centre` | Which patterns have data where the Bragg condition is met |
| `families` | Groups of patterns that are equivalent by symmetry |
| `without_margin` | The part of the patterns that has data |
| `angle`, `scale_bar`, `bare` | Range of beam directions, scale bar, frame of a picture |
| `fraction_of_beam` | Experiment and simulation as fractions of the incident beam |
| `measured_patterns` | Figure of all measured patterns |
| `comparison` | Figure of experiment, simulation and difference |
| `write_figures` | Writes both, and their captions, in the folder with the results |

## `pylix_modules/corrected.py`

Measured patterns with the distortion taken out (`save_corrected = 1`).

| Function | What it does |
|---|---|
| `undistort` | The opposite of `sim.move`, for one image. 0 = no data, before and after |
| `two_halves` | The distortion from each half of the patterns, to see how well it is known |
| `corrected_experiment` | All measured patterns without the distortion |
| `save_stack` | Saves images as a .tif with one page for each |
| `write_corrected` | Writes the patterns, a description and the figures in the folder `corrected` |

## `pylix_modules/joint.py`

Several data sets of the same material, LACBED patterns or cRED data, with one structure. The least squares are in
`sim.refine_together` and `cred.refine`.

| Function | What it does |
|---|---|
| `data_settings` | The settings of each data set, from the lists in felix.inp |
| `read_patterns_list` | Reads felix.hkl, from the folder of the data set if there is one |
| `separate` | A copy of everything for each data set |
| `own_value` | The value that a variable has in one data set |
| `share_variables` | Gives all data sets the variables of a stage |
| `start_patterns` | `sim.start_refinement` for several sets of LACBED patterns |
| `keep_structure` | The structure for one data set and its record, after the last stage |
| `run` | Everything for several sets of LACBED patterns, called by the main program |

## `pylix_modules/cred.py`

Everything that is different for continuous rotation data. `x` is the rotation axis and the beam travels along −z, as in PETS.

**Input**

| Function | What it does |
|---|---|
| `Rotation` | The data: orientation, angle of each frame, reflections and their intensity in each frame |
| `steady_angles` | A constant speed, if the angles in the file are noisy |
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
| `structure_table` | U\_g / K for a list of indices, the elastic and absorptive part, of all atoms or some of them |
| `Block` | A few frames that share a list of beams |
| `index_code` | One number for each triple of indices |
| `index_table` | The different indices in a list of arrays, and where each of them is |
| `choose_beams` | The beams for each few frames of the rotation, chosen once. More for the frames that need more |
| `make_table` | The structure factors that are needed, and where each block finds them |
| `propagate` | As sim.propagate, for several blocks at once |
| `prepare_block` | The number of angles in each frame, and the effect of an inclined surface |
| `block_matrix` | The matrix of the potential, and the deviation parameters |
| `simulate` | Intensity of each reflection in each frame, averaged over the range of angles |
| `table_slopes` | Derivatives of the structure factors for all variables |
| `derivatives` | Derivatives of the intensities for all variables, from the eigenvectors of the structure matrix |
| `direct_slopes` | Derivatives of the integrated intensities, or of single frames, for the refinement |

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
| `mosaic_matrix`, `principal_widths` | Anisotropic mosaic: matrix, half widths and axes |
| `tilt_axes` | The axis in the crystal of the tilt that moves each reflection |
| `limited_blur`, `blur_text` | Limits of these values, and how they are printed |
| `frame_pairs` | All pairs of frames of the same reflection, for `blur_matrix` |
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
| `start_together` | `start_refinement` for several data sets |
| `Part` | One data set in a refinement, with its thickness, widths, simulation and derivatives |
| `all_equations` | Least-squares equations of all data sets together |
| `refine` | Refines all variables, the thickness, its spread and the angular width of the beam together by least squares, for one or more data sets |
| `check_beams` | Compares the simulation with one that has at least twice as many beams |

**Results**

| Function | What it does |
|---|---|
| `blurred` | Simulated rocking curves with the width that experimental ones have |
| `fit_curves` | Finds the width of the rocking curves |
| `save` | Tables of the reflections, the orientation of each frame, and the rocking curves |
| `prepare` | Reads a data set, and finds its orientation, thickness and beams |
| `compare_only` | For `refine_mode = 'S'` |
| `finish` | Everything that is written for each data set |
| `run` | Everything for cRED data, called by the main program |

## `pylix_modules/ecp.py`

| Function | What it does |
|---|---|
| `valence_electrons` | Number of valence electrons of an element, for the inelastic mean free path |
| `inelastic_mean_free_path` | TPP-2M formula |
| `turn` | Directions of electrons after scattering |
| `escaped_energy` | Monte Carlo simulation: the energy of electrons that leave the crystal, from any depth and direction |
| `mean_depth` | Mean depth of the collisions that give the contrast, for `ecp_depth = 0` |
| `directions` | Wave vector of each pixel |
| `deviations` | Deviation parameters of all beams |
| `choose_pool` | All reflections up to `g_limit`, and how strong each could be |
| `Differences` | Tables of the potential and of the atoms for all **g** − **h**, and matrices from them |
| `Block` | The beams and matrices for directions that are close together. Weak beams are replaced by the modes that they form together. `Block.correct` adds the weakest beams, each on its own. `Block.channelling` gives the yield for one direction and all depths |
| `one_block` | Yield for all directions in a block |
| `overlapping_blocks` | Divides the pattern into blocks that overlap and are blended |
| `different_pixels` | Pixels that are not equivalent by symmetry |
| `prepare` | Wave vectors, beams and tables |
| `simulate` | The patterns |
| `strongest_bands` | Which bands to label |
| `draw` | A pattern with axes in degrees and indexed bands |
| `save` | Writes the `.tif` and `.png` files |
| `run` | Everything, called by the main program |

## `pylix_modules/pylix_class.py`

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
