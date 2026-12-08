#!/usr/bin/env python3
import argparse
from itertools import product
from math import isfinite
from pathlib import Path


def read_snapshot(path):
    with path.open(encoding="ascii") as snapshot:
        box = tuple(map(float, snapshot.readline().split()))
        count = int(snapshot.readline())
        if len(box) != 3 or any(not isfinite(length) or length <= 0 for length in box):
            raise ValueError("expected three positive box lengths")
        if count <= 0:
            raise ValueError("expected a positive particle count")

        particles = []
        for line in snapshot:
            coordinates = tuple(map(float, line.split()))
            if not coordinates:
                continue
            if len(coordinates) != 3 or not all(map(isfinite, coordinates)):
                raise ValueError("expected three finite coordinates per particle")
            particles.append(tuple(value % length for value, length in zip(coordinates, box)))

        if len(particles) != count:
            raise ValueError(f"header declares {count} particles, found {len(particles)}")
    return box, particles


def main():
    parser = argparse.ArgumentParser(description="Tile a periodic snapshot twice along each axis.")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    try:
        box, particles = read_snapshot(args.snapshot)
        with args.output.open("x", encoding="ascii") as result:
            result.write(" ".join(format(2 * length, ".17g") for length in box) + "\n")
            result.write(f"{8 * len(particles)}\n")
            for cell in product(range(2), repeat=3):
                shift = tuple(index * length for index, length in zip(cell, box))
                for x, y, z in particles:
                    result.write(f"{x + shift[0]:.17g} {y + shift[1]:.17g} {z + shift[2]:.17g}\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
