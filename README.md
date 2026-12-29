# Fast Physics

Draw a small warm part and see how air and heat move around it. A neural network paints the answer in about a second on an ordinary processor, and says when not to believe it. For the built-in examples the full simulation is shown beside it.

![Star beside its full simulation](handoff/shots/2-star-unsure-spots.png)

## Run it

You need Python 3.12 to 3.14.

```
python start.py
```

The first start installs JAX and NumPy (about 120 MB). No graphics card and no simulation software needed. The page opens at http://127.0.0.1:8046.

Starting from the code instead of the zip, the trained networks are not included: see "Rebuild everything".

## Results

157 test cases, scored once. 55 new shapes; 6 of the 11 shape families were never in training. Errors are typical errors, in percent of the wind speed and of the temperature difference.

| | Wind | Heat |
|---|---|---|
| Nearest known case | 7.3% | 2.8% |
| Smooth fit (PCA and kernel ridge) | 4.5% | 0.69% |
| **Network** | **0.85%** (worst 3.5%) | **0.44%** (worst 1.3%) |
| Two real solvers compared with each other | 0.42% | 0.05% |

**The warning.** None of the 157 answers was off by more than 5%, so it was tested on 72 deliberately difficult cases (cups, spirals, needles). It flagged all 26 bad answers, and 26 of the 46 good ones too.

**Not covered by these numbers:** shapes behind which the air never settles. 8 test cases and 3 difficult ones had no steady simulation to compare with and were left out. This starts at about 0.46 m/s, and the warning finds only 4 of the 15 such cases in the study. From 0.5 m/s the app therefore says of every drawn shape "Right only if the air stays steady".

**Speed.** One shape, on an i9-13900H laptop. The network's time includes the warning.

| | Wind error | One processor core | RTX 4050 laptop card |
|---|---|---|---|
| Full simulation, 8,400 triangles | reference | 6.2 s | |
| Coarse simulation, 2,250 triangles | 0.69% | 2.4 s | |
| Network | 0.85% | 0.76 s | 0.028 s |

So on equal hardware it is 3 times faster than a simulation of about the same error, and 8 times faster than the full one. The data took 1.6 hours to simulate and the networks 20 minutes to train, so it only pays off after roughly 1,100 shapes on the card (2,900 against the coarse simulation). Other projects were using two to three of the laptop's 20 threads during the measurement.

## How it works

- **Data:** OpenFOAM simulates the air, FEniCSx the heat. SU2 and Elmer repeat 75 cases independently. All four were first checked against exact or published answers.
- **Network:** a U-Net in plain JAX, 1.8 million numbers, about 6 minutes of training on an RTX 4050 laptop card.
- **Warning:** three networks answer each question twice, the second time mirrored. Disagreement means guessing. The limit was set on shape families hidden from the networks.

## Limits

2D, a 1 mm part, steady slow air (0.05 to 0.6 m/s). No turbulence, no rising warm air, no swinging wakes. Compared with simulations only, never with a real measurement.

## Rebuild everything

Needs Docker and an NVIDIA card. Takes several hours.

```
docker build -f docker/solvers.Dockerfile -t fast-physics-solvers:1 docker
docker build -f docker/jax.Dockerfile -t fast-physics-jax:1 docker
./rebuild.sh
```

## Tests

From a fresh checkout, with Python 3.12 to 3.14 (on Windows; elsewhere use `.venv/bin/python`):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt pytest
.venv\Scripts\python -m pytest
```

The tests that need the trained networks or the simulations are skipped when those are missing.

More: [PLAN.md](PLAN.md) for decisions and all results, [EXPLAIN.md](EXPLAIN.md) in plain words, [SKILLS.md](SKILLS.md).
