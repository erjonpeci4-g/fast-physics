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
- Left out: warm air rising. For 1 mm and at most 40 °C, buoyancy against wind (Richardson number) is at most about 0.24 at Re 5. Also left out: 3D, turbulence, radiation, swirling (unsteady) wakes.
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

## Results on the way
- **573 of 585 cases have a steady answer.** 12 never settled in 4,000 steps, twice, with two settings: 8 test cases at Re 39 to 44 and 4 training triangles. In the two looked at closely, drag kept swinging, so the wake itself swings and there is no steady picture. They are left out and counted, not hidden. An earlier limit of 1,500 steps had also thrown out one slow but steady case (plus two examples); those were run again.
- **Two solvers, same cases (75):** wind differs by 0.42% of the wind speed on average (worst case 0.79%), heat by 0.05% (worst 0.11%). Total heat lost differs by 0.14%, drag by 3.9% on average and 11% for one sharp triangle: drag depends on the pressure right at the corners, so drag is not shown in the app.
- **Baselines on validation:** nearest known cases 5.2% wind, 1.6% heat. The smooth fit (PCA and kernel ridge) is much stronger, so it is the one to beat. Its first grid had the best setting at the edge, so the grid was made wider.
- First 60-epoch trial of the network, no protection: validation wind error 0.76%, heat 0.43%, five minutes of training. No instability by itself at that learning rate.
- Fixed for the final training before it began: 150 epochs, learning rate 0.002, warm-up 200 steps, clipping at 1, averaging of weights 0.998, three seeds.
- **Solvers against published values** (round part, walls moved far away): drag 2.01 (OpenFOAM) and 2.02 (SU2) at Re 20, published 2.00 to 2.06; 1.51 and 1.52 at Re 40, published 1.50 to 1.54. Heat (Nusselt number) 2.44 from both at Re 20, published 2.43 to 2.46; 3.25 from both at Re 40, published 3.20 to 3.26. On the finest mesh at Re 40 OpenFOAM did not settle; the three coarser ones agree within 1%.
- **A coarse simulation is a strong rival.** With a quarter of the triangles (about 2,200) the same solvers are off by only 0.69% wind and 0.39% heat. That is the one to compare speed with.
- **Instability, as a labelled experiment** (`ml/unstable.py`, 6 settings, 2 seeds, 30 epochs, `results/instability.json`). Training did not blow up by itself at the learning rate in use (0.002), so it was provoked with one six times higher.
  - High rate, no protection: the loss jumped to between 4 and 18 billion; the wind error ended at 13% and 25%.
  - Warm-up alone only delayed it: it learned for a few epochs, then blew up as the rate reached its peak (25% and 27%).
  - Clipping alone did not stop the jump but let the network recover (3.4% and 3.5%). Both together: 3.1% and 5.0%.
  - Lower rate with both: never above a loss of 3.1, ended at 0.9% and 0.9%. Without protection at that rate: 1.1% and 1.2%.
  - So the cause was the learning rate, and lowering it was the fix. Clipping limits the damage and warm-up alone does not. The trap: after a blow-up the loss curve comes back down and looks healthy at the end, but the network is three to five times worse. The largest gradient of every epoch is logged for that reason.
- **Final training:** three seeds, validation wind error 0.55 to 0.66%, heat 0.29 to 0.33%, 5 to 7 minutes each. No run became unstable.
- **The warning, tuned on left-out families** (each family predicted by networks that never saw it): only 6 of 356 cases were bad (over 5% typical error). The limit catches 5 of the 6 with 6 false alarms among 350 good cases. Ranking: 0.99 (0.5 is guessing), against 0.89 for the simple rule "how far is this from a shape I know". Six bad cases is a thin base for a limit; the test shows whether it holds. All settings were committed before the test was scored.
- **The test (scored once, 157 cases, 55 shapes):** wind error 0.85% on average (95% range 0.72 to 1.01, worst 3.5%), heat 0.44% (0.36 to 0.52, worst 1.3%). New shapes of known families: 0.50% wind. Families never seen: 1.15%. Speeds outside the training range: 0.97%. The smooth fit gets 4.5% and 0.69%, the nearest known case 7.3% and 2.8%. The network beat the smooth fit on every one of the 157 cases. Two real solvers differ by 0.42% wind and 0.05% heat among themselves.
- **The test could not judge the warning:** not one of the 157 cases was bad (over 5%), so there was nothing to catch; it raised 2 false alarms. So a separate stress set of 25 deliberately difficult shapes (thin plates, cups, spirals, combs, needles) at 3 speeds was made afterwards, with networks and limits untouched. It says nothing about average accuracy, only about the warning.
- **The warning on the stress set** (72 cases with a steady answer; 3 without are not counted here): 26 bad, all 26 flagged; 26 of 46 good ones flagged too. Ranking 0.97, against 0.91 for the distance rule. Worst error among those called trustworthy: 3.0%. Per spot it is weaker: the stripes cover 45% of the wrong spots, and 22% of the striped spots are really wrong (over 10%).
- **Speed** (one core of an i9-13900H, medians, `results/speed_*.json`): full simulation 6.2 s; coarse with 2,250 triangles 2.4 s; network with warning 0.76 s, 0.48 s on four cores, 0.028 s on the RTX 4050. The coarse one is off by 0.69%, the network by 0.85%, so at about equal error and on equal hardware the gain is 3 times. Below about 2,000 triangles the simulation hardly gets faster, because starting the programs takes over. Load during the measurement: 2 to 6 of 20 threads, other projects included. Cost first: 1.6 hours of simulation (training and tuning shapes) and 20 minutes of training; 1.7 hours of training with the 15 extra networks behind the warning.
- **Repeat:** network 0 trained again: error 0.56% and 0.56%, answers 0.18% (wind) and 0.09% (heat) apart, limit set beforehand 1%. Not bit-identical. Six simulations again: at most 0.0004 apart at any point.
- **App:** 64 tests pass. While an answer is on its way the old picture fades and the page says "Estimating"; before, it briefly showed the last shape under the new name. The zip was started from an empty folder (14.4 MB, first start 4.5 minutes).

- **Tests:** 67 now, with three for the note about swinging air.

## Known limits
- **Swinging air.** From about 0.46 m/s (Re 31) some shapes have no steady answer: 12 of the 71 study cases at Re 30 or more, and 3 of the 25 hard shapes at Re 33. The network cannot see it, and neither can the warning: it flags only 4 of these 15.
  - The 157 test cases and the 72 hard cases contain only shapes that settled, so the error numbers and the "26 of 26" say nothing about swinging air.
  - For drawn shapes the app therefore says "Right only if the air stays steady" from 0.5 m/s up, the first dial speed above the slowest unsettled case. A review found that it first said so only at 0.62 m/s, and called a dumbbell at 0.5 m/s trustworthy although its simulation never settled.
  - The next lower dial speed, 0.36 m/s (Re 24), had no unsettled case, but the hard shapes were not run at exactly that speed.
- The app refuses very thin drawings (area under 8% of the square of their length).
- The case limit of the warning rests on 6 bad cases, all triangles. It held on the stress set, at the price of many false alarms.
