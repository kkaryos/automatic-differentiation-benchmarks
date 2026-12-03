from __future__ import annotations

import argparse
import csv
from pathlib import Path


def synthetic_cross_section(energy_eV: float) -> float:
    """Return a deterministic synthetic resonance curve in barns."""
    resonances = ((985.0, 0.42, 0.8), (1000.0, 1.8, 0.45), (1014.0, 0.72, 1.1))
    value = 0.25
    for center, amplitude, half_width in resonances:
        offset = energy_eV - center
        value += amplitude * half_width**2 / (offset**2 + half_width**2)
    return value


def write_synthetic_table(path: Path) -> None:
    start_eV = 950.0
    step_eV = 0.05
    count = 2001
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("energy_eV", "cross_section_barn"))
        for index in range(count):
            energy = start_eV + index * step_eV
            writer.writerow((f"{energy:.12g}", f"{synthetic_cross_section(energy):.17g}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination CSV path")
    args = parser.parse_args()
    write_synthetic_table(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
