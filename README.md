# Felix-python
A python version of the Felix code for Bloch wave simulation of electron diffraction

## Use
Put `felix.cif`, `felix.hkl`, `felix.inp` and, for a refinement, a folder of
experimental patterns `DM3_{size}x{size}` (one material only) in the working folder and run
`felixrefine.py`. All options are explained in `felix.inp`.

Needs numpy, scipy, matplotlib, scikit-image and PyCifRW; threadpoolctl makes it faster.

After a refinement the structure is saved as `*_refined.cif`. Set `output_folder` in `felix.inp`
to keep results out of this folder, since git tracks everything in it.

* `felixrefine.py` reads the input and sets up the refinement
* `pylix_modules/pylix.py` crystallography, scattering factors, structure factors, files
* `pylix_modules/simulate.py` simulation, comparison with experiment, refinement, plots
* `pylix_modules/pylix_class.py`, `pylix_dicts.py` variables and tables
* `pylix_modules/Wyckoff.csv` Wyckoff positions, used for atoms without a Wyckoff symbol in
  `felix.cif`. It is an unchanged file from [spglib](https://github.com/spglib/spglib), under the
  licence in `Wyckoff_LICENSE.txt`

`python -m pytest test_felix.py` runs the tests (less than a minute).

## Important
Between 13 April 2026 (f00d999) and this version the atomic numbers of Ne, Ca, Zn, Zr, Sn, Nd,
Yb, Hg, Th and Fm were wrong (e.g. Ca = 2, Sn = 5). In addition, in all versions before this one
that use the Bird & King absorption model with s = g/2, absorption falls off much too quickly with
scattering angle. Refinements made with those versions should be repeated: the figure of merit
does not show the problem.
