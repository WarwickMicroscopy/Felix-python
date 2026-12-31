# -*- coding: utf-8 -*-
"""
Do several refinements give the same structure?

    python combine_results.py folder1 folder2 ...      (or *_result.json files)

Each refinement with Felix saves *_result.json, with the refined values and
their covariance.  This program compares the structural variables (coordinates,
occupancies, displacement parameters, charges) of refinements from different
zone axes, thicknesses or specimens, that were done with the same felix.cif.

It first tests if they agree.  Only then does it make sense to combine them:
data from different specimens, or areas of one specimen, may be of different
structures.  chi squared per degree of freedom should be about 1.  The
uncertainties of a refinement don't include errors of the model, so 2 or 3 is
still good; the combined uncertainties are increased to allow for this.
Values that are far from the others are marked.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2

STRUCTURE = {20, 21, 22, 23, 24, 25, 26, 27, 28, 50, 51, 52}


def read_result(path):
    """names, values and covariance of the structural variables"""
    path = Path(path)
    if path.is_dir():
        found = sorted(path.rglob("*_result.json"))
        if len(found) != 1:
            raise ValueError(f"{path} has {len(found)} files *_result.json")
        path = found[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    k = [i for i, t in enumerate(data["types"]) if t in STRUCTURE]
    cov = np.array(data["covariance"], float)[np.ix_(k, k)]
    return dict(path=path, names=[data["names"][i] for i in k],
                values=np.array(data["values"], float)[k], covariance=cov,
                figure_of_merit=data["figure_of_merit"])


def combine(results):
    """
    Least-squares mean with the full covariances.  A variable may be missing
    from some of them.  Returns names, values, sigma (as they are), chi
    squared, degrees of freedom, and for each result the deviations of its
    values from the mean of the others, in units of their uncertainty.
    """
    names = list(dict.fromkeys(n for r in results for n in r["names"]))

    def mean(chosen):
        normal, vector = np.zeros((len(names),) * 2), np.zeros(len(names))
        for r in chosen:
            a = np.array([[n == m for m in names] for n in r["names"]], float)
            w = np.linalg.pinv(r["covariance"], rcond=1e-14, hermitian=True)
            normal += a.T @ w @ a
            vector += a.T @ w @ r["values"]
        cov = np.linalg.pinv(normal, rcond=1e-14, hermitian=True)
        return cov @ vector, cov, np.diag(normal) > 0

    values, cov, _ = mean(results)
    chi, number, deviations = 0.0, 0, []
    for r in results:
        k = [names.index(n) for n in r["names"]]
        d = r["values"] - values[k]
        chi += d @ np.linalg.pinv(r["covariance"], rcond=1e-14,
                                  hermitian=True) @ d
        number += len(d)
        others = [x for x in results if x is not r]
        if others:
            v, c, known = mean(others)
            s = np.sqrt(np.diag(r["covariance"]) + np.diag(c)[k])
            deviations.append(np.where(known[k], (r["values"] - v[k]) / s, np.nan))
        else:
            deviations.append(np.full(len(k), np.nan))
    return names, values, np.sqrt(np.diag(cov)), chi, number - len(names), deviations


def main(argv=None):
    """compare the refinements, and print a table"""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="folders or *_result.json")
    results = [read_result(p) for p in parser.parse_args(argv).results]
    names, values, sigma, chi, free, deviations = combine(results)
    reduced = chi / max(free, 1)
    for n, r in enumerate(results):
        print(f"{n+1}: {r['path']}  figure of merit {100*r['figure_of_merit']:.2f}%")
    print(f"\n{'':14s}" + "".join(f"{n+1:>19d}" for n in range(len(results)))
          + f"{'together':>19s}")
    for i, name in enumerate(names):
        row = f"{name:14s}"
        for r, d in zip(results, deviations):
            if name in r["names"]:
                k = r["names"].index(name)
                mark = "*" if abs(d[k]) > 3 else " "
                row += f"{r['values'][k]:10.4f}({np.sqrt(r['covariance'][k, k]):.4f}){mark}"
            else:
                row += f"{'-':>18s} "
        print(row + f"{values[i]:10.4f}({sigma[i]*max(1, np.sqrt(reduced)):.4f})")
    if free > 0:
        print(f"\nchi squared {chi:.1f} for {free} degrees of freedom, "
              f"{reduced:.1f} each, probability {chi2.sf(chi, free):.2g}")
        print("The results agree" if reduced < 3 else "The results agree roughly, "
              "look at the values marked *" if reduced < 9 else
              "The results are NOT the same: don't use the values together")
        print("* is more than 3 sigma from the others together")
    return names, values, reduced


if __name__ == "__main__":
    main()
