# Skills shown, where they are, and what each one changed

| Skill | Where | Measured effect |
|---|---|---|
| Airflow simulation with OpenFOAM | `sim/openfoam.py`, `sim/mesh.py` | 573 steady cases for training and testing. Drag of a round part 2.01 at Re 20, published 2.00 to 2.06 |
| Independent airflow check with SU2 | `sim/su2.py` | 75 cases again: wind differs by 0.42% on average, 0.79% at worst. That is the floor for any error quoted here |
| Heat simulation with FEniCSx | `sim/heat_fenics.py` | Within 0.002% of an exact answer on the finest mesh |
| Independent heat check with Elmer | `sim/heat_elmer.py`, `sim/velocity_from_file.f90` | 75 cases again: heat differs by 0.05%. Its first run returned zeros and still said "ALL DONE"; the exact-answer check caught it |
| Checking solvers before trusting them | `sim/validate.py`, `results/validation.json` | Exact answers, a published benchmark (lid-driven box), published drag and heat, each on several meshes. One of the finest runs did not settle and is reported |
| Neural network in JAX, without a ready-made layer library | `ml/net.py`, `ml/train.py` | Wind error 4.5% (best simple method) to 0.85%; better on 157 of 157 test cases |
| Baselines first | `ml/baselines.py` | The nearest known case is off by 7.3%, a tuned smooth fit by 4.5%. The fit was the one to beat |
| Test made of new things, scored once | `sim/shapes.py`, `ml/score.py` | 55 new shapes, 6 of 11 families never trained on, speeds inside a gap and outside the range. Settings were committed before scoring |
| Unstable training: provoke, find the cause, fix | `ml/unstable.py`, `results/instability.json` | A learning rate 6 times higher made the loss jump to 18 billion (error 13% and 25%). Lower rate, warm-up and clipping: 0.9%. A labelled experiment, it did not happen by accident |
| Knowing when not to trust the network | `ml/trust.py`, `ml/hard.py` | On 72 difficult cases it flagged all 26 bad ones, and 26 of the 46 good ones too. Only shapes whose air settled are counted; of 15 that never settled it flagged 4, so the app adds a separate note from 0.5 m/s |
| Fair speed comparison | `sim/bench.py`, `ml/bench.py`, `sim/compare.py` | One shape: full simulation 6.2 s, coarse simulation of about the same error 2.4 s, network 0.76 s, all on one processor core; network on the graphics card 0.028 s |
| Reproducibility | `docker/`, `rebuild.sh`, `ml/repeat.py` | Training again from the same start: error 0.56% both times, the two answers 0.18% apart (limit 1%). Not bit-identical on the card. Six simulations again: at most 0.0004 apart anywhere |
| Sharing one graphics card between projects | `gpu_run.sh` | Training split into short turns, each run about 6 minutes |

## Tried, and did not help or was left out
- **Drag in the app.** The two airflow solvers themselves differ by 3.9% on average and 11% for one sharp triangle, so it is not shown.
- **Warm-up alone** did not stop the blow-up, it only delayed it. Clipping alone limited the damage.
- **The stripes on very strange shapes.** When a whole answer is bad, they cover only 45% of the wrong spots. The sentence "Don't rely on this one" is the reliable part.
- **"How far is this from a known shape?" as the warning:** a decent signal (0.91 on the hard shapes) but weaker than the networks' disagreement (0.97).
