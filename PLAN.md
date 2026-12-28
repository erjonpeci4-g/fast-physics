# Fast Physics: plan, decisions, results

**Goal.** A small part (1 mm across, like a chip resistor) sits in slow moving air and is warmer than the air. Draw its shape, set the wind, and see the air and the heat at once, with the places marked where the answer should not be trusted.

**Who it is for.** Someone comparing many shapes quickly before running the slow, exact simulation on the few that matter.

## Existing work, and what is different here
Neural networks that imitate flow solvers are a large field. This is not the first.
- [DeepCFD](https://arxiv.org/abs/2004.08826) (2020): U-Net for steady laminar flow around random shapes. The closest one.
- [FlowBench](https://arxiv.org/abs/2409.18032) (2024): over 10,000 simulations, some with heat, and several networks compared.
- [CFDBench](https://arxiv.org/abs/2310.05963), AirfRANS, NVIDIA PhysicsNeMo: benchmarks and toolkits.
- [McGreivy and Hakim](https://arxiv.org/abs/2407.07218) (Nature Machine Intelligence, 2024): 60 of 76 papers claiming to beat a solver compared with a weak one. Their rule is followed here: compare speed at equal error.
- Uncertainty for these networks: [a 2026 NVIDIA study](https://arxiv.org/abs/2609.25430) compares methods on AirfRANS and crash data.

Different here: (1) every kind of data has a second, independent solver, so there is a measured floor for "error"; (2) the test is split by shape family, not at random; (3) the warning is tuned on families held out of training, and scored on how many bad cases it catches; (4) speed is compared with a coarse simulation of equal error, not only with the fine one; (5) anyone can draw a shape and see it.

## The physics, kept small
- 2D, steady, laminar, incompressible air. Size 1, wind 1, viscosity 1/Re. For 1 mm in air (1.5e-5 m²/s), Re = wind in m/s × 66.7.
- Heat is carried by the wind and spreads by conduction (Prandtl 0.71). The part has one fixed temperature. The result scales exactly with the temperature difference, so the temperature slider costs nothing.
- Left out: warm air rising. For 1 mm and at most 40 °C, buoyancy against wind (Richardson number) is at most about 0.2 at Re 5. Also left out: 3D, turbulence, radiation, swirling (unsteady) wakes.
- Box: 10 sizes before, above and below the part, 20 behind. That blocks 5% of the box, which raises drag a few percent over open air. Same for every solver and every case.
- Mesh: about 9,000 triangles, 0.03 on the part.

## Data
585 cases: 120 training shapes × 3 speeds, 20 validation × 3, 55 test × 3. All speeds of a shape stay in the same split.
- Families trained on: ellipse, rectangle, triangle, polygon, blob. Families only in the test: airfoil, half disc, cross, L, star, arrow.
- Training speeds: Re 5 to 35, never 15 to 20. Every test shape is run at one normal speed, one inside the gap, and one outside the range (3 to 4, or 39 to 44).

## Decisions
- One container for all four solvers, one for JAX with the card. JAX has no Windows build that uses the card.
- FEniCSx and Elmer both get OpenFOAM's wind, so their difference is about the heat solver only. Each solver builds its own mesh with another meshing method.
- Elmer comes from its Ubuntu archive, which only keeps the newest build, so that one version cannot be pinned by number. The built image was version 26.2 (28 Dec 2026).
- SU2 8.5.0, OpenFOAM v2512, FEniCSx 0.11.0, Gmsh 4.15, JAX 0.12.2.
- OpenFOAM stops when both residuals are under 1e-5. Going on to 1e-6 changed drag by less than 0.005% on two cases.

- OpenFOAM's pressure solver was changed from GAMG to PCG with looser inner steps after 38 cases: 40% less processor time, drag the same within 0.02%. The first 38 cases were kept.
- Look: claimed in `Projects/DESIGNS.md` on 28 Dec: a wind tunnel running edge to edge across an olive page. The first grey-green version was dropped for being too close to contract-reader.

## Licences
OpenFOAM GPL-3.0, SU2 LGPL-2.1, FEniCSx LGPL-3.0, Elmer GPL-2.0 (solver LGPL-2.1), Gmsh GPL-2.0, JAX and Optax Apache-2.0, NumPy and SciPy BSD. They run in containers and are not shipped in the zip. All data was simulated here.

## What went wrong, and how it was found
- **Elmer said "ALL DONE" and returned zero everywhere.** The equation was attached to body 1, but the mesh called it 9. The exact-answer check caught it (100% off). The code now reads the body number and refuses an empty field.
- **The simulation run stalled at 96 cases without an error.** Its three workers retired after 20 cases each and were not replaced (`ProcessPoolExecutor` with `max_tasks_per_child`). Found because no new file had appeared for 18 minutes. It now uses `multiprocessing.Pool`.

## Where it stands (28 Dec, 17:35), and how to go on
Done: solvers built and checked (`results/validation.json`), case runner, network, baselines, warning, scoring, app page, tests that need no network. JAX sees the card in its container.
Not done, in order:
1. `python -m sim.run_cases` until all 585 are there, then `--examples`, `--check`, `--coarse .5 .35 .25 .18` (all inside `./solvers.sh`, all resumable).
2. `python -m sim.validate open` and the two refined Re 40 cylinders again (`cylinder re=40 fine=1.41`, `fine=2.0`: they failed under the older, stricter stopping rule).
3. `sim.compare`, `ml.baselines`, training (`no-<family>` x5, `final`), `ml.trust`, `ml.score` once, `sim.bench` and `ml.bench` on a quiet laptop. Order as in `rebuild.sh`. The training code has never run to the end yet.
4. A real training instability, or a clearly labelled experiment. A second run to show it repeats.
5. `ml.export`, look at the app with the real networks, README, SKILLS, EXPLAIN, `handoff/`, zip tested from an empty folder.
