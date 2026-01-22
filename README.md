# Memristor model

Simple model of a memristor based on Poisson equation, heat equation and kinetic 
Monte-Carlo O-vacancies dynamics. See [model.pdf](doc/model.pdf) for some details.

## Python prototype

A lightweight Python port of the C++ control flow lives in `script/memristor_sim.py`.
It mirrors the stage ordering of the original simulator (initialisation →
filament extraction → potential/heat update → Monte Carlo stepper) but uses
simple Python lists instead of FEM tooling so it runs without compilation.

Usage examples:

```bash
python script/memristor_sim.py --rounds 10 --seed 1
python script/memristor_sim.py --dft-params my_overrides.json --grid-z 15
```

The `--dft-params` flag accepts a JSON file whose keys correspond to parameter
names in `SimulationParams` (e.g. `activation_energy_ev`,
`filament_resistivity`, or `grain_boundary_resistivity`). Unknown keys are
ignored so additional metadata can be stored alongside the overrides.
