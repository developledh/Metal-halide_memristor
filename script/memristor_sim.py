"""Lightweight Python prototype of the memristor simulator.

This module mirrors the main control flow of the original C++ entrypoint
(`src/memristor.cpp` and `src/simulator.hpp`) but uses lightweight Python data
structures instead of FEM/Monte Carlo engines. The design keeps the same stages
(mesh init -> filament extraction -> potential/heat update -> Monte Carlo
stepper) and allows overriding physical parameters with DFT results.  Use
``--dft-params`` to supply a JSON file with overrides.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# Physical constants (SI units)
BOLTZMANN = 1.380649e-23
ELECTRON_VOLT = 1.602176634e-19


@dataclass
class SimulationParams:
    """Container for tunable simulation parameters.

    Default values match the magnitudes used in ``params.hpp`` but are kept in
    plain SI units to make DFT substitutions straightforward.
    """

    # Grid and Monte Carlo knobs
    grid_spacing: float = 0.25e-9
    initial_filling: float = 0.06
    debye_frequency: float = 1e13
    activation_energy_ev: float = 1.1
    steps_per_round: int = 25_000
    max_step_duration: float = 0.25e-3

    # Filament extraction
    min_filament_radius: int = 4
    filament_filling_threshold: float = 0.2

    # Resistivity
    filament_resistivity: float = 2.4e-6  # Ohm * m
    grain_boundary_resistivity: float = 5e3  # Ohm / m

    # Thermal / electrical environment
    ambient_temperature: float = 300.0  # K
    bias_sweep_rate: float = 200.0  # V / s
    max_bias: float = 3.4  # V
    max_current: float = 25e-6  # A

    # Geometry (coarse axis-aligned box rather than a FEM mesh)
    system_radius_nm: float = 10.0
    system_height_nm: float = 15.0
    grid_size_z: int = 21

    @classmethod
    def from_dft(cls, overrides: Dict[str, float]) -> "SimulationParams":
        """Create a parameter set with DFT-provided overrides applied.

        Only known attributes are updated; unknown keys are ignored so the JSON
        file can contain additional metadata without breaking the run.
        """

        base = cls()
        for key, value in overrides.items():
            if hasattr(base, key):
                base = replace(base, **{key: value})
        return base

    @property
    def activation_energy_j(self) -> float:
        return self.activation_energy_ev * ELECTRON_VOLT


class MonteCarloGrid:
    """Toy Monte Carlo occupancy grid.

    The real code evolves oxygen vacancy occupancy using a kinetic Monte Carlo
    solver. Here we use a simple probabilistic toggle per step so that the
    control flow is reproducible and fast to run.
    """

    def __init__(self, shape: Tuple[int, int, int], seed: int | None = None):
        self._rng = random.Random(seed)
        x, y, z = shape
        self.occupancy: List[List[List[bool]]] = [
            [[False for _ in range(z)] for _ in range(y)] for _ in range(x)
        ]

    def fill_uniform(self, filling: float) -> None:
        for x in range(len(self.occupancy)):
            for y in range(len(self.occupancy[x])):
                for z in range(len(self.occupancy[x][y])):
                    self.occupancy[x][y][z] = self._rng.random() < filling

    def n_occupied(self) -> int:
        return sum(
            1
            for plane in self.occupancy
            for row in plane
            for cell in row
            if cell
        )

    def is_occupied(self, x: int, y: int, z: int) -> bool:
        return self.occupancy[x][y][z]

    def estimate_step_duration(self, rate: float, max_step_duration: float) -> float:
        # Expected waiting time for the next event.
        return min(max_step_duration, 1.0 / max(rate, 1e-18))

    def run(self, steps: int, step_limit: float, rate: float) -> Tuple[int, float]:
        """Advance the grid and return (#changes, elapsed_time)."""

        elapsed = 0.0
        flips = 0
        x_max, y_max, z_max = len(self.occupancy), len(self.occupancy[0]), len(
            self.occupancy[0][0]
        )

        for _ in range(steps):
            expected_wait = self.estimate_step_duration(rate, step_limit - elapsed)
            elapsed += expected_wait
            if elapsed >= step_limit:
                break

            x = self._rng.randrange(x_max)
            y = self._rng.randrange(y_max)
            z = self._rng.randrange(z_max)
            self.occupancy[x][y][z] = not self.occupancy[x][y][z]
            flips += 1

        return flips, elapsed


class Simulator:
    def __init__(self, params: SimulationParams, seed: int | None = None):
        self.params = params
        self.seed = seed

        self.system_radius = params.system_radius_nm * 1e-9
        self.system_height = params.system_height_nm * 1e-9

        self.grid_center_xy = int(self.system_radius / params.grid_spacing)
        self.grid_size_xy = 1 + 2 * self.grid_center_xy
        self.grid_size_z = params.grid_size_z

        self.core_heat = [0.0 for _ in range(self.grid_size_z)]
        self.core_potential = [0.0 for _ in range(self.grid_size_z + 1)]

        shape = (self.grid_size_xy, self.grid_size_xy, self.grid_size_z)
        self.mc_grid = MonteCarloGrid(shape, seed=seed)
        self.metallic_regions = [False for _ in range(self.grid_size_z)]

        self.bias = 0.0
        self.resistance = 0.0

    # Initialization -----------------------------------------------------
    def init(self) -> None:
        self.mc_grid.fill_uniform(self.params.initial_filling)
        # Mark top/bottom slices as metallic electrodes to mirror C++ logic
        self.metallic_regions[0] = True
        self.metallic_regions[-1] = True

    # Physics helpers ----------------------------------------------------
    def compute_filament_shape(self) -> List[int]:
        radii = [0 for _ in range(self.grid_size_z)]

        for z in range(self.grid_size_z):
            occup = [0 for _ in range(self.grid_center_xy + 1)]
            total = [0 for _ in range(self.grid_center_xy + 1)]

            for x in range(self.grid_size_xy):
                xd = float(x) - self.grid_center_xy
                for y in range(self.grid_size_xy):
                    yd = float(y) - self.grid_center_xy
                    r = int(round(math.hypot(xd, yd)))
                    if r > self.grid_center_xy:
                        continue
                    occup[r] += int(self.mc_grid.is_occupied(x, y, z))
                    total[r] += 1

            for idx in range(1, len(occup)):
                occup[idx] += occup[idx - 1]
                total[idx] += total[idx - 1]

            for r in range(self.grid_center_xy, self.params.min_filament_radius - 1, -1):
                if total[r] == 0:
                    continue
                frac = occup[r] / total[r]
                if frac >= self.params.filament_filling_threshold:
                    radii[z] = r
                    break

        return radii

    def compute_potential_and_heat(self, filament_shape: Iterable[int]) -> Tuple[float, List[float]]:
        filament_shape = list(filament_shape)
        resistivity = [0.0 for _ in range(self.grid_size_z)]

        for idx, radius in enumerate(filament_shape):
            if self.metallic_regions[idx]:
                continue
            if radius > 0:
                area = math.pi * (self.params.grid_spacing * radius) ** 2
                resistivity[idx] = self.params.filament_resistivity / area
            else:
                resistivity[idx] = self.params.grain_boundary_resistivity

        total_resistivity = sum(resistivity)
        self.resistance = self.params.grid_spacing * total_resistivity
        current = self.bias / max(self.resistance, 1e-18)

        for i in range(self.grid_size_z):
            self.core_heat[i] = current ** 2 * resistivity[i]

        self.core_potential[0] = 0.0
        accumulated = resistivity[0] * 0.5
        for z in range(1, self.grid_size_z):
            self.core_potential[z] = current * self.params.grid_spacing * accumulated
            accumulated += resistivity[z]
        self.core_potential[-1] = self.bias

        return current, resistivity

    def limiting_resistance(self, external_bias: float) -> float:
        resistance = abs(external_bias) / max(self.params.max_current, 1e-18) - self.resistance
        return max(0.0, resistance)

    # Driver -------------------------------------------------------------
    def run(self, rounds: int) -> None:
        self.init()

        bias_history = []
        current_history = []

        temperature = self.params.ambient_temperature
        hop_rate = self.params.debye_frequency * math.exp(
            -self.params.activation_energy_j / (BOLTZMANN * temperature)
        )

        external_bias = 0.0
        sweep = 0
        time = 0.0

        for i in range(rounds):
            filament_shape = self.compute_filament_shape()
            current, _ = self.compute_potential_and_heat(filament_shape)

            est_duration = self.mc_grid.estimate_step_duration(
                hop_rate, self.params.max_step_duration
            )
            flips, step_duration = (0, self.params.max_step_duration)
            if est_duration < self.params.max_step_duration:
                flips, step_duration = self.mc_grid.run(
                    self.params.steps_per_round, self.params.max_step_duration, hop_rate
                )

            external_bias += (-1 if sweep == 1 else 1) * step_duration * self.params.bias_sweep_rate
            lim_res = self.limiting_resistance(external_bias)
            self.bias = external_bias - lim_res * current
            time += step_duration

            if external_bias >= self.params.max_bias:
                sweep = 1
            if sweep == 1 and external_bias < -self.params.max_bias:
                sweep = 2
            if sweep == 2 and external_bias > 0:
                break

            bias_history.append(self.bias)
            current_history.append(current)

            print(
                f"Step {i+1:03d} | time={time*1e3:7.3f} ms | flips={flips:5d} | "
                f"bias={self.bias:5.2f} V | current={current*1e6:7.3f} uA | "
                f"R={self.resistance/1e3:7.3f} kOhm"
            )

        print("\nSimulation completed")
        print(f"Stored {len(bias_history)} IV points")


def load_dft_file(path: Path) -> Dict[str, float]:
    with path.open() as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=30, help="Number of simulator loops to run")
    parser.add_argument("--grid-z", type=int, default=None, help="Override the vertical grid size")
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed")
    parser.add_argument(
        "--dft-params",
        type=Path,
        default=None,
        help="Path to a JSON file containing DFT-derived parameter overrides",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    overrides: Dict[str, float] = {}
    if args.dft_params:
        overrides = load_dft_file(args.dft_params)

    params = SimulationParams.from_dft(overrides)
    if args.grid_z:
        params = replace(params, grid_size_z=args.grid_z)

    simulator = Simulator(params, seed=args.seed)
    simulator.run(args.rounds)


if __name__ == "__main__":
    main()
