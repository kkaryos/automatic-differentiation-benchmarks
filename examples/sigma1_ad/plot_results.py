from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from synthetic_table import synthetic_cross_section


BACKENDS = {
    "autodiff.csv": "autodiff C++",
    "xad.csv": "XAD",
    "pytorch.csv": "PyTorch C++ Autograd",
    "clad.csv": "Clad",
}


def read_results(results_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    by_backend: dict[str, list[dict[str, Any]]] = {}
    finite_difference: list[dict[str, Any]] = []
    for filename, label in BACKENDS.items():
        path = results_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing {filename}; run the corresponding Sigma1 example first")
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        backend_rows = [row for row in rows if row["backend"] != "reference"]
        reference_rows = [row for row in rows if row["backend"] == "reference"]
        if not backend_rows or not reference_rows:
            raise ValueError(f"{filename} contains no derivative or finite-difference rows")
        for row in rows:
            for key in ("energy_eV", "temperature_K", "cross_section_barn", "d_sigma_dT_barn_per_K"):
                row[key] = float(row[key])
        by_backend[label] = backend_rows
        if not finite_difference:
            finite_difference = reference_rows
        else:
            expected = [(row["energy_eV"], row["d_sigma_dT_barn_per_K"]) for row in finite_difference]
            actual = [(row["energy_eV"], row["d_sigma_dT_barn_per_K"]) for row in reference_rows]
            if expected != actual:
                raise ValueError(f"finite-difference references differ in {filename}")
    return by_backend, finite_difference


def build_figures(results_dir: Path, output_dir: Path) -> dict[str, dict[str, float]]:
    backends, reference = read_results(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    energies = [row["energy_eV"] for row in reference]
    reference_derivative = [row["d_sigma_dT_barn_per_K"] for row in reference]
    temperature = reference[0]["temperature_K"]
    summary: dict[str, dict[str, float]] = {}

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    fine_energy = [950.0 + index * 0.1 for index in range(1001)]
    axis.plot(fine_energy,
              [synthetic_cross_section(energy) for energy in fine_energy],
              color="black", linestyle="--", linewidth=1.3, label="Synthetic table at 0 K")
    for label, rows in backends.items():
        rows.sort(key=lambda row: row["energy_eV"])
        axis.plot([row["energy_eV"] for row in rows],
                  [row["cross_section_barn"] for row in rows],
                  linewidth=1.2, alpha=0.85, label=f"Broadened ({label})")
    axis.set(title=f"Synthetic cross-section and Doppler broadening at {temperature:g} K",
             xlabel="Incident neutron energy (eV)", ylabel="Cross-section (barns)")
    axis.legend(fontsize=8, ncol=2)
    _save(figure, output_dir / "sigma1_broadening")

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    axis.plot(energies, reference_derivative, color="black", linestyle="--",
              linewidth=1.6, label="Central finite difference (h = 0.1 K)")
    for label, rows in backends.items():
        modes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            modes[row["mode"]].append(row)
        for mode, mode_rows in modes.items():
            mode_rows.sort(key=lambda row: row["energy_eV"])
            axis.plot([row["energy_eV"] for row in mode_rows],
                      [row["d_sigma_dT_barn_per_K"] for row in mode_rows],
                      linewidth=1.15, label=f"{label} ({mode})")
    axis.set(title=f"Temperature derivative of the broadened synthetic cross-section ({temperature:g} K)",
             xlabel="Incident neutron energy (eV)",
             ylabel="Temperature derivative (barns K$^{-1}$)")
    axis.legend(fontsize=8, ncol=2)
    _save(figure, output_dir / "sigma1_temperature_sensitivity")

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for label, rows in backends.items():
        ordered = sorted(rows, key=lambda row: (row["mode"], row["energy_eV"]))
        for mode in sorted({row["mode"] for row in ordered}):
            mode_rows = [row for row in ordered if row["mode"] == mode]
            absolute_error = [
                abs(row["d_sigma_dT_barn_per_K"] - reference[index]["d_sigma_dT_barn_per_K"])
                for index, row in enumerate(mode_rows)
            ]
            summary[f"{label} {mode}"] = {
                "max_absolute_difference_from_finite_difference": max(absolute_error),
                "rms_difference_from_finite_difference": (
                    sum(error * error for error in absolute_error) / len(absolute_error)
                ) ** 0.5,
            }
            axis.semilogy([row["energy_eV"] for row in mode_rows],
                          [max(error, 1e-18) for error in absolute_error],
                          linewidth=1.1, label=f"{label} ({mode})")
    axis.set(title="AD versus central finite difference on synthetic input",
             xlabel="Incident neutron energy (eV)",
             ylabel="Absolute derivative difference (barns K$^{-1}$)")
    axis.legend(fontsize=8, ncol=2)
    _save(figure, output_dir / "sigma1_derivative_difference")

    (output_dir / "comparison_summary.json").write_text(
        json.dumps({
            "input": "deterministic synthetic resonance table",
            "temperature_K": temperature,
            "finite_difference_step_K": 0.1,
            "results": summary,
            "interpretation": "Differences from finite differences are comparisons, not independent accuracy certification.",
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _save(figure: plt.Figure, stem: Path) -> None:
    figure.savefig(stem.with_suffix(".png"), dpi=220)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Sigma1 AD example outputs.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = build_figures(args.results_dir, args.output_dir)
    for method, values in summary.items():
        print(f"{method}: max |AD - FD| = {values['max_absolute_difference_from_finite_difference']:.6g}")


if __name__ == "__main__":
    main()
