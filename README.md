# Felix-python

Bloch-wave simulation of electron diffraction, for three kinds of experiment:

| | What it does | Example |
|---|---|---|
| **D-LACBED** | Digital large-angle convergent-beam patterns: simulation, and refinement of crystal structures, composition, charge and structure factors | [examples/D-LACBED](examples/D-LACBED) (simulation), this folder (refinement) |
| **cRED** | Continuous rotation (3D) electron diffraction data from PETS2: refinement of crystal structures | [examples/cRED](examples/cRED) |
| **ECCI** | Electron channelling patterns in an SEM: simulation | [examples/ECCI](examples/ECCI) |

## Quick start

1. Install Python 3.10 or later with numpy, scipy, matplotlib, scikit-image and PyCifRW.
   threadpoolctl is optional and makes the calculation faster.
2. Copy one of the example folders to somewhere outside this one, since git tracks everything in it.
3. Go to the copy and run

   ```
   python <path to Felix>/felixrefine.py
   ```

The results are in a new folder with the name of the material, `Si`. Then put in your own `felix.cif` and change `felix.inp`.

## The examples

Each one has a `felix.cif`, and a short `felix.inp` with comments.

**D-LACBED**, a few seconds. Patterns of silicon along [110] for three thicknesses, as `.png` and `.bin`. The patterns to
calculate are listed in `felix.hkl`.

**cRED**, a few minutes. Refines the *B* factor of silicon with real data: a file with the orientation and one with rocking
curves. The result should be a thickness of 184 nm and *R* = 7.6 %, with a report in `Si_report.pdf`. *B* is 0.29 Å², lower than
the accepted value of about 0.5 Å²; the reason is not known.

**ECCI**, less than a minute. Channelling patterns of silicon along [001] at 20 kV, ±10°, for two depths. The `.png` also has the
indices of the strongest bands, the `.tif` has the values. No `felix.hkl` is needed.

**D-LACBED refinement**, one to three minutes. Run `python felixrefine.py` in this folder. This is LiNbO<sub>3</sub> along [1 -1 0], with 63
experimental patterns in `DM3_168x168`. Coordinates, *B* factors of Nb and O, and the convergence angle are refined. The
result should be a thickness of 120.5 nm and a figure of merit of 4.0 % in the final simulation, in the folder `LiNbO3`. It
has `plot = 2`: started from a command line it waits until each graph is closed, use `plot = 0` to avoid this.

## Your own data

| | Files needed | What switches it on |
|---|---|---|
| D-LACBED simulation | `felix.cif`, `felix.hkl`, `felix.inp` | `refine_mode = 'S'` |
| D-LACBED refinement | the same, and the patterns in `DM3_{size}x{size}` | `refine_mode = 'BD'` etc. |
| cRED | `felix.cif`, `felix.inp`, `.cif_pets` and `reflprofiles_*.dat` from PETS2 | `cred_file = '...'` |
| ECCI | `felix.cif`, `felix.inp` | `ecp = 1` |

`dlacbed_felix.py`, one of the D-LACBED data processing scripts, makes all of the files for a refinement from the aligned patterns
and a `.cif`.

## Documentation

* [Step by step](docs/refinement_guide.md): how to do a refinement, [with cRED data](docs/refinement_guide.md#continuous-rotation-data-cred)
  too, or [a channelling pattern](docs/refinement_guide.md#electron-channelling-patterns)
* [Reference](docs/reference.md): all options, the output, and how it works
* [`felix.inp`](felix.inp) in this folder: every setting is explained at the top
* [The code](docs/code.md), file by file
* [Results from old versions](docs/reference.md#results-from-old-versions) that may be wrong
