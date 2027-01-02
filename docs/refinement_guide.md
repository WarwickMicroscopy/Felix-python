# How to refine a structure with Felix

This is a general procedure. Nothing in it depends on one material. The parts where you have to
decide something are marked **You decide**. For other kinds of data see [cRED](#continuous-rotation-data-cred) and
[electron channelling patterns](#electron-channelling-patterns).

## What you need

| Input | Where it comes from |
|---|---|
| Aligned patterns, their indices, lattice and symmetry | `dlacbed_process.py`, then `dlacbed_align.py` |
| `felix.hkl`, `DM3_*` folder, and an outline `felix.inp` | `dlacbed_felix.py` |
| Starting structure, `.cif` | **You**: from a database or X-ray refinement. All the elements that may be there must be in the list of atoms, also those that share a site |
| Accelerating voltage | **You** |
| Surface normal of the specimen | **You**. The default is the beam direction. It only matters for a tilted specimen |
| Range of thickness to search | The outline has 30–200 nm. Change it if you know better |
| Which atoms share a site, starting charges | **You**, only for occupancies and charge |

## Step by step

### 1. Make the input

```
python dlacbed_process.py
python dlacbed_align.py
python dlacbed_felix.py
```

All three read `d-lacbed.inp`; the last one needs `cif = ...` in it. Then check the lines marked
`CHECK` in the new `felix.inp`.

The symmetry found by `dlacbed_align.py` is used here. Equivalent patterns were averaged, so only
one of each set goes into `felix.hkl`. The direction `x_direction` is put along a mirror line, so
Felix can leave out equivalent pixels. Which pixels are equivalent is decided by Felix from the
structure, not from the data, since the calculation has to have the symmetry of the model. The two
should be the same. If not, there is a warning, and that is useful: either the space group in the
`.cif` is wrong, the specimen was tilted, or the data were averaged with too much symmetry.

### 2. Find the thickness, and test the indices

```python
refine_stages = ['BDH']
indexing_test = 1
checks        = []
```

The first simulation covers the whole range of thickness. Look at the graph of figure of merit and
thickness in the report: there should be one clear minimum, not at the end of the range.

The indices are only known to within the symmetry of the *lattice*, which can be higher than that of
the crystal. For example the positions of the discs are the same for +*c* and −*c* of a polar
crystal. `indexing_test` compares them and uses the better one. If the starting structure is too
poor to decide, there is a warning.

Check now that there are enough beams, before comparing any structures. Put `'beams'` in `checks`, or
simulate once with twice as many. **A short zone axis such as ⟨001⟩ of a perovskite needs many more
beams than a long one**: 100–140 in each part of the pattern, `accurate_beams` of about 200 and
`min_reflection_pool` of 700. With too few beams the wrong structure can win.
Felix compares the first simulation with one that has 1.5 times as many beams. With `auto_beams = 1` it then
increases the number until this makes no difference, which is safest; otherwise it only gives a warning if the
number is too small. After the last simulation it also checks every pattern: with too few beams a pattern loses the 2-fold
axis about its own centre. If more beams do not bring it back, the crystal has no mirror perpendicular to the beam and
nothing is wrong. Heavy atoms need more, 120 (50 nm thick) to 180 (100 nm). **A superlattice needs about
twice as many again**, since its weak reflections are also beams: for an ordered double perovskite along ⟨110⟩
with 120 instead of 240 beams the order parameter was wrong by many standard deviations.

With good data and a good structure the figure of merit is 1–5 %. If it is over 20 %, stop and find
out why before refining anything else: wrong zone axis, thickness range, voltage or structure.

### 2a. Is the thickness the same everywhere?

The beam can move over the specimen while the patterns are collected, or the specimen can drift. Then
one side of every pattern is thicker than the other. Signs of this are a poor match of patterns that
looks like fringes in the wrong places, and symmetry that is good in the centre of 000 and bad at its
edges. Mode **`T`** refines the increase of the thickness from the centre to the top and to the right
edge, two variables, e.g. `refine_stages = ['BDHT']`. Use it when it is a significant improvement.

**Use the patterns that were not averaged** (`*_unaveraged_uncropped.tif`) in this case. Averaging
equivalent patterns mixes different thicknesses, and can't be undone.

### 3. Structure with neutral atoms: `BDH`

Coordinates, isotropic displacement parameters and the scale of the angles (`convergence_angle`).
Always refine H; it is known very precisely from the patterns and errors in it affect everything
else.

### 4. Add one thing at a time

Each stage adds something, and Felix tests if it was worth it by comparing the match of every
pattern before and after.

| Question | Stages | Other changes to `felix.inp` |
|---|---|---|
| Anisotropic displacements | `['BDH', 'BEH']` | |
| Composition of a shared site | `['BDH', 'BCDH']` | `occupancy_sites` = the atoms on the site |
| Cation order (double perovskite, inversion of a spinel) | `['BDH', 'BCDH']` | `exchange_sites = [[i, j]]`, one atom on each of the two sites, which both need all of the elements in the `.cif` |
| Vacancies on one site | `['BDH', 'BCDH']` | `occupancy_sites = [i]`, one atom, not the others on its site |
| Charge transfer | `['BDH', 'BDHJ']` | `scatter_factor_method = 4`, `charge_sites`, and starting `_atom_site_pv` in the `.cif` |
| Charge, and size of the atoms | `['BDH', 'BDHJ', 'BDHJK']` | as above |
| Charge transfer in a molecular crystal | `['BD', 'BDK', 'BDJK']` | `same_kappa = 1`, `charge_groups` |
| All of these | `['BDH', 'BDHJ', 'BDHJK', 'BCDHJK']` | as above |

**You decide** what makes sense for the material:

* *Occupancy and B of the same atom* have a similar effect. A light element that replaces another
  light one, or a small amount of anything, may be impossible to find.
* *Occupancy and charge.* If the bonding is ignored, its effect may be explained by a false
  composition. So refine charge before occupancy when both are possible.
* *An occupancy that goes to zero* may only mean that the model scatters too much. In covalent crystals bonding changes the
  low-order structure factors by 1-5 %, as much as several % of another element. Refine a standard of known composition from the
  same session in the same way: first with one element on the site and its occupancy free (`occupancy_sites = [0]`), then with
  mode A. The ratio of each |V| times the cell volume to that of the standard, against |g|, gives the composition and the
  change of B, and most of the effect of bonding cancels.
* *Charge* needs starting values: use the ionic model with some covalency, e.g. O with 7 valence
  electrons (O⁻) and the rest from neutrality. The last atom in `charge_sites` balances the charge
  of the others. An atom without valence electrons (Li⁺, Mg²⁺) can't be refined and needs a small
  number such as 0.001, since 0 means a neutral atom.
* *Many atoms.* The charge of every atom is usually too much to ask, and their size (kappa) can hide the charge: bonded
  hydrogen is smaller than a free atom, with a kappa of about 1.2. Use one kappa for each element (`same_kappa = 1`), and
  refine charges of whole groups or the scale of a set of assumed charges (`charge_groups`). Compare the stages `'BDK'`
  and `'BDJK'`: this shows what the charge adds. A stage without J or K uses neutral Kirkland atoms.
* *Charge of heavy atoms* (Cs to Lr). Their orbitals (Koga et al., 2000) are not relativistic, so they only give the
  change from the neutral atom, which is relativistic. The outer s shell of atoms like Pb and Bi is really somewhat smaller, and
  a refined kappa includes this. The 4f and 5f electrons of the lanthanides and actinides are part of the core.
* *Charge on a mixed site*, e.g. Na and Bi: only the total charge of the site matters. Leave one of the elements out of
  `charge_sites`.
* `common_scale = 1` is needed for composition and charge. It is only right for patterns that were
  processed together from one data set, as `dlacbed_process.py` does. The check `'model'` gives a
  warning if it is wrong.

### 5. Check the answer

Add

```python
checks = ['patterns', 'model', 'beams', 'start', 'recover', 'profile']
```

`'patterns'`, `'model'` and `'beams'` are quick and worth doing every time. The others take about as
long as the refinement, and are for the final result.

What to look for in the report:

| Sign | Meaning |
|---|---|
| *Improvement* less than twice its uncertainty, and only about half of the patterns better | The extra variables are not needed. Don't quote their values as a result |
| *Specific* less than 10–20 % | The variable can be imitated by others. Look at the correlations: a combination may be known well |
| *Effect of model* larger than the uncertainty | The real uncertainty is this one |
| `'beams'` changes something by more than one σ | Increase `min_strong_beams`, `accurate_beams` and `min_reflection_pool` |
| `'start'` gives another answer | There is more than one minimum, or it had not converged |
| `'recover'` does not find the known answer | The data can't give this variable, however good the fit looks |
| `'profile'` is flat | The same |

### 6. Compare models, not only values

A good fit and a small uncertainty do not show that the model is right. If another model is
chemically possible (vacancies instead of a dopant, an atom on another site, another space group),
put it in a second `felix.cif` and refine it in the same way. When both have the same figure of
merit, the data can't tell which is right, and another zone axis or another method is needed.

**When the space group is not known**, for example a perovskite with tilted octahedra:

* Make a `.cif` for each possible structure, in *every orientation* that gives the same pattern of
  spots (all domains). Use the same number of beams and the same stages for all of them.
* Don't start with the atoms exactly on a more symmetrical position. The first derivative is zero
  there, so they never move. Start with a small displacement (a tilt of 4–5°).
* One zone axis shows the structure **projected along the beam**. Coordinates along the beam have no
  effect, unless upper-layer reflections are in the pattern. Set `fix_along_beam = 1`, or they drift.
  Felix gives a warning if a coordinate has no effect. An atom that moves along the beam is still refined if one
  of its equivalents moves across it, as in a cubic crystal along ⟨111⟩.
* In projection a rotation of the octahedra about the beam that is reversed in alternate layers is the
  same as any other sequence with equal amounts of both, and also as a crystal with many stacking
  faults. **The matrix reflections can't tell them apart.** Look for superlattice reflections, also in
  selected area patterns with long exposures.
* Check the indices of a diffraction pattern with the *calibration* of the image, not only from its
  geometry. In a square net a mistake of 45° and √2 is easy to make.
* To see if two areas are domains of one phase, refine each with the structure found for the other one
  (only thickness, scale and distortion). Compare the increase of the figure of merit with that for a
  structure that is known to be wrong.

### 6a. Several zone axes, thicknesses or specimens

Refine each data set by itself, with the same `felix.cif` and the same variables. Then

```
python combine_results.py folder1 folder2 ...
```

compares the values, using the covariance of each refinement (`*_result.json`), and tests if they are the
same within their uncertainty. **Only combine them if they are.** Two specimens, or two areas of one, can have a
different composition, cation order or domain. Start with data from one crystal, then one session, then
different specimens.

Each zone axis is blind to something. In a double perovskite with doubled cubic cell *a*, reflections with all
even indices don't depend on the order of the B cations, and hardly on the oxygen coordinate *x* ≈ ¼. Only
zones with odd reflections, e.g. ⟨110⟩, show them. Sites that a zone can't separate need the same B, `equal_b`.

To refine them together, use `data_folders`, see the [reference](reference.md#several-sets-of-lacbed-patterns). Refine each one
on its own first: if the structures do not agree within their uncertainties, a joint refinement only hides that.

### 7. Structure factors: mode `A`

This refines the amplitudes (volts) and phases (degrees) of the structure factors themselves, so
it needs no model of the bonding. It comes last: coordinates, displacement parameters and thickness
have to be right first, since errors in them end up in the structure factors.

```python
refine_mode   = 'AH'      # don't refine the atoms at the same time
refine_stages = []
no_of_ugs     = 12        # those with the smallest |g|, or give a list, ug_list
image_binning = 2
```

Use the refined `.cif`, thickness and convergence angle as the start. Felix finds the equivalent
reflections, with their phases, from the space group. Phases that symmetry fixes at 0 or 180° are not
refined, and in a polar crystal one phase is kept to fix the origin.

* Only reflections at right angles to the beam are measured well, so **one zone axis gives the
  projection of the potential along the beam**, not a map in three dimensions. The `.xplor` files are
  in three dimensions, but whatever was not refined is that of the model.
* Which ones to refine: give a generous number, e.g. `no_of_ugs = 40`, and `ug_max_sigma = 0.1`. Felix first calculates how much
  each structure factor changes the patterns, and its uncertainty including the correlation with all the others. It
  leaves out those that can't be measured to 0.1 V, or 0.03 V if they have no pattern of their own and only act by
  multiple scattering. The table is in the log. Without
  `ug_max_sigma` they are used in order of |g|, and Felix gives a warning for those without a pattern.
* Ripples in the maps (Gibbs phenomenon) come from a series that ends suddenly. `*_refined.xplor`, the whole potential, uses the
  model beyond the refined structure factors, up to where they are negligible. The difference maps fade out at the largest refined |g|,
  `map_taper`. If Felix warns that the outermost ones are still different from the model, refine more, or
  improve the displacement parameters: the difference is not bonding, which only changes small |g|.
* Phases contain the positions of the atoms, but in a centrosymmetric structure they can only be 0 or 180°. To see if
  atoms move away from the symmetric positions, use a `.cif` with lower symmetry (e.g. only the lattice translations, with a list of
  `_space_group_symop_operation_xyz`): then all phases are free, except those that fix the origin.
* Start again with one amplitude 5-10 % wrong. It should come back to the same value.
* Before calling a difference from neutral atoms charge transfer, check that one set of charges, with their sum zero, explains all
  the structure factors, and in all the zone axes.
* Compare with *neutral atoms* to see the bonding, and with the *model* to see what kappa refinement
  missed. Look at the map divided by its uncertainty before believing a feature.
* Repeat it with a second specimen or data set. Agreement between the two is the best test.
* All errors of the model (absorption, displacement parameters) go into the structure factors. The
  uncertainties do not include them.

### 8. Unit cell and voltage: modes `F`, `G` and `I`

These are not independent of the other variables. The cell, the convergence angle and the voltage
all change the scale of the pattern, so refine only one of F, H and I unless you have a reason, and
look at the correlations. The result can't be better than the calibration of the data: if the
patterns were made with a fixed axial ratio or angle, that is what will be found.

## Continuous rotation data (cRED)

Process the data with PETS2 as usual, and export the file for dynamical refinement (`.cif_pets`) and the
reflection profiles. Then, in a copy of [examples/cRED](../examples/cRED) outside the Felix folder:

0. **Check the integration in PETS.** The `reflection size` has to be larger than the spots, with all of their tails. If
   it is too small, the part that is lost is different for each reflection, and no refinement can correct this. Integrate
   with two sizes: the ratio of the intensities should be nearly constant. Check also that the smallest d\* includes the
   strong reflections with low angles. Or let Felix measure the frames again, with `cred_frames` and `pixel_size`. This
   doesn't depend on the settings of the integration in PETS, only on its unit cell and orientation.
1. **Orientation and thickness.** Use `refine_mode = 'S'` and a range of thicknesses, e.g. 20 to 300 nm in steps of
   10 nm. Look at the error of the Bragg positions first. With the rolling window it should be a small part of the
   angle of a frame. The value printed is for reflections left out of the fit, so if a smaller `orientation_window` makes
   it larger the window is too narrow. If it is still large, look at `*_reflections.txt` for the frames where it goes wrong.
2. **Beams.** The change with more beams is printed. More than 1% is too much: increase `min_strong_beams` and
   `g_limit`. High-angle reflections need a large `g_limit`, at least 3 Å⁻¹.
   Large cells have many more beams and need a smaller `g_limit`. Check with the change that is printed.
   A change much smaller than the *R* factor of the fit makes no difference to the result, so use fewer beams at first.
   Use `scatter_factor_method` 4 or 5 only for charge (step 8), it is slower and brings nothing for coordinates and *B*.
3. **Refine** *B* first (`'D'`), then the coordinates (`'BD'`), with `refine_stages`.
4. **Scale and shape of the crystal.** Try `scale_points = 8` and `thickness_spread = 0.2`. Keep them if *wR* is clearly
   better. They can change *B*, so compare the values with and without.
5. **Angular spread of the beam.** `beam_spread = 0.02` averages over a Lorentzian range of beam directions, and refines
   its width. It is slow, so add it when the rest is right. A good starting value is the angle of the rocking
   curves, which is printed at the end of a refinement without it. Afterwards that angle is only what is still missing,
   and should be small.
6. **Look at the rocking curves.** `plot_curves = 'misfit'` writes a .pdf with all of them, the worst first. A wrong
   shape for strong reflections points to the thickness or orientation. The right shape with a wrong area points
   to the structure, the scale, or the measured intensity.
7. **Single frames.** `fit_frames = 1` uses the shape of the curves too. It is about twice as slow. Do it when the
   integrated intensities fit well, and use `thickness_spread` with it. If the widths of the curves are wrong for some
   directions, `anisotropic_mosaic = 1` refines a mosaic spread that depends on the direction in the crystal.
8. **Charge** (`'J'`) and structure factors (`'A'`) work as for D-LACBED patterns, with scatter_factor_method 4 or 5
   for charge. They need a very good match before, since the effect is on a few reflections with small |g|.

9. **Several data sets.** More crystals in other orientations give more independent reflections, and show if a result can be
   repeated. Refine each one first, and compare the coordinates. Then make `cred_file` a list to refine them together, see the
   [reference](reference.md#continuous-rotation-data-cred). *R* of each data set should be nearly as good as on its own. If it is
   much worse, the structures are not the same, or the model is wrong for one of them.

The uncertainties come from the scatter between groups of equivalent reflections. Systematic errors, for example
of the intensities from PETS or diffuse scattering, are not included.

## Electron channelling patterns

For the backscattered intensity in an SEM against the direction of the beam, e.g. to choose the tilt for ECCI. This is a
simulation only. The settings and the model are described in the [reference](reference.md#electron-channelling-patterns).

1. **Copy [examples/ECCI](../examples/ECCI)** to a new folder outside the Felix folder. Put in your own `felix.cif`, and change
   the crystal and microscope settings in `felix.inp`.
2. **Check the displacement parameters** in the `.cif`. They change the contrast directly. The column has to be what its name
   says: *B* = 8π²*U*, so *B* values in a column called `U_iso` make the vibrations far too large.
3. **Choose the orientation.** `incident_beam_direction` and `normal` are directions in the crystal, [*uvw*], but `x_direction` is a
   reciprocal lattice vector, (*hkl*). For a hexagonal crystal along [001], (0 1 0) and [0 1 0] are 30° apart. If
   `x_direction` is along a mirror line only half of the pattern is calculated.
4. **First run**: `image_radius = 30` and `g_limit = 1.2`, to check the orientation. The `.png` has the indices of the strongest bands.
5. **Beams.** Then use `g_limit = 0`, which is 2.0 Å⁻¹, and compare with a larger value, at least in a small pattern. A small
   `g_limit` gives the main bands but loses fine lines. Heavy atoms and low voltages need more. The time increases quickly with
   `g_limit` and with the size of the unit cell. For a final result `ecp_accuracy = 1` is a little better, but slower.
6. **Depth.** `ecp_depth = 0` calculates the mean depth. Always add one or two larger values, e.g. `[0.0, 300.0]`, which take
   very little more time. The calculated depth is an estimate and probably on the small side. Only trust features that are
   there for all reasonable depths.
7. **Compare with experiment.** The `.tif` is the yield relative to no channelling, of the electrons that have contrast. A real image also
   has a large background, so compare the pattern and not the absolute contrast. It may be rotated or a mirror image. Use
   `ecp_blur` for the convergence of the beam.

### Contrast between two domains

Calculate one pattern for each domain, **with the same direction of the beam, the same surface normal and the same direction
up in the microscope**, only written with the indices of each domain. Then the same pixel in both is the same tilt of the
beam, and the difference divided by the mean is the contrast.

For the 180° domain of a polar crystal, which is the inverted structure, there are two ways that give the same result:

* change the sign of all coordinates in the `.cif` and keep `felix.inp`. This only works if the space group has the same
  symmetry operations after an inversion; or
* keep the `.cif` and change the sign of `incident_beam_direction`, `x_direction` and `normal`, all three. Then **flip the
  pattern left to right**. The flip has no effect if `x_direction` is in a mirror plane that contains the beam.

`incident_beam_direction` is the way the electrons travel, into the crystal. So a beam along +**c** enters through the −*c* face.

Differences between domains can be much smaller than the contrast of the pattern, so they need more care: repeat them with a
larger `g_limit` and another depth, and do not use features that change. Surface charge and relaxation of the surface are not included.

### Limits of channelling patterns

* The crystal is perfect: patterns, but not images of defects. A thin film on a substrate is not included.
* Each electron contributes until its first inelastic collision. Those that still channel afterwards are left out.

## An example of `felix.inp`

This is for an oxide with a dopant (atom 3) that shares the site of atom 0, with charge transfer
between atoms 1 and 2. The lines that change from one material to another are marked `#*`.

```python
incident_beam_direction = [1, -1, 0]                            #*
x_direction             = [0, 0, 1]                             #*
normal                  = [1, -1, 0]                            #*
convergence_angle       = 0.93565                               #*
image_radius            = 108                                   #*
data_symmetry           = 2                                     #*
accelerating_voltage_kv = 200.0                                 #*
initial_thickness       = 700.0                                 #*
final_thickness         = 1600.0                                #*
delta_thickness         = 25.0

scatter_factor_method   = 4      # 0 without charge
absorption_method       = 2
absorption_per          = 0.0
min_reflection_pool     = 300
min_strong_beams        = 110
auto_beams              = 1       # more if this is not enough
accurate_beams          = 160
g_limit                 = 0.0
debye_waller_constant   = 0.5

image_processing        = 2       # refine blur_radius too, it needs no extra simulations
blur_radius             = 1.0
image_binning           = 2
background_order        = 2       # a smooth background is left free in each pattern
correlation_type        = 4
distortion_sigma        = 1.0
common_scale            = 1
weighting_flag          = 1

refine_mode             = 'BDH'
refine_stages           = ['BDH', 'BDHJ', 'BDHJK', 'BCDHJK']    #*
atomic_sites            = []
occupancy_sites         = [0, 3]                                #*
charge_sites            = [2, 1]                                #*
precision               = 0.00005

indexing_test           = 1
checks                  = ['patterns', 'model', 'beams', 'start', 'recover', 'profile']

output_folder           = ''
save_corrected          = 0       # 1 = also save the experiment without the distortion, for figures
write_flag              = 0
plot                    = 0
debug                   = 0
```

## What changes in each stage

Felix does this by itself with `refine_stages`. To do it by hand, change these lines and use
`*_refined.cif` as the next `felix.cif`, with its thickness and convergence angle.

| Stage | `refine_mode` | `scatter_factor_method` | Thickness | Starting structure |
|---|---|---|---|---|
| indices and thickness | – | 0 | whole range | `.cif` |
| 1 structure | `'BDH'` | 0, neutral atoms | from the search | `.cif` |
| 2 charge | `'BDHJ'` | 4 | from stage 1 | stage 1, with starting charges |
| 3 size of the atoms | `'BDHJK'` | 4 | from stage 2 | stage 2 |
| 4 composition | `'BCDHJK'` | 4 | from stage 3 | stage 3 |
| final simulation | – | 4 | refined | stage 4, `image_binning = 1` |

## Limits

* The figure of merit can't be lower than the noise allows. Weak patterns can have a figure of merit of
  5–30 % with a perfect model, so compare strong patterns with strong patterns.
* The crystal is perfect. Stacking faults and domains that overlap along the beam are not included.

* The handedness of a chiral crystal can't be found in this way, unless the handedness of the camera
  image is known.
* The absorption model only includes thermal diffuse scattering. Static displacements around a
  dopant are absorbed in B.
* One zone axis may not be enough. Variables that can't be separated in one zone often can in
  another.
