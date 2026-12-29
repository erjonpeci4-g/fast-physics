# Fast Physics, for the portfolio

**One line:** Draw a small warm part and see how air and heat move around it, from a neural network that also says when not to believe it.

**Three numbers**
1. **0.85%** average wind error (worst 3.5%) on 157 simulated cases with shapes it had never seen; the best simple method gets 4.5%. Heat: 0.44%. Measured in percent of the wind speed (or of the temperature difference), scored once with settings fixed before.
2. **26 of 26** bad answers flagged on 72 deliberately difficult cases. Say with it: it also flagged 26 of 46 good ones, so it is careful, not precise. It covers only shapes whose air settles.
3. **3 times faster at about the same error**: 0.76 s against 2.4 s for a coarse simulation, both on one processor core (i9-13900H). Against the full simulation (6.2 s) 8 times. On the graphics card (RTX 4050 laptop) the network needs 0.028 s, 87 and 220 times faster, but that compares a card with a core. Median of 8 shapes for the simulation and 42 for the network, with the warning included. The laptop was not idle: other projects were using two to three of its 20 threads.

**Say openly:**
- The large test had no bad case at all, so the warning was tested on a second, harder set made afterwards.
- A coarse simulation is a strong rival: with a quarter of the triangles it is slightly more accurate than the network (0.69% wind error).
- Getting the data took about 1.6 hours of simulation (training and tuning shapes) and training took 20 minutes of graphics card time for the final networks, 1.7 hours with the ones needed to tune the warning, so it pays off only for many shapes.
- Everything is checked against simulations. Nothing was measured in a real wind tunnel.
- 8 test cases and 3 difficult ones never settled in the simulation and are left out of both numbers. From about 0.46 m/s the air behind some shapes swings; the warning caught only 4 of 15 such cases, so from 0.5 m/s the app says of drawn shapes "Right only if the air stays steady".

**Limits:** 2D, a 1 mm part, slow steady air (0.05 to 0.6 m/s). No turbulence, no rising warm air, no swinging wakes.

**Do not say:** that it replaces simulation, that it is the first (DeepCFD, FlowBench and others came before), or that it was tested on real parts.

**Good story for the video:** draw a round pebble: trusted. Draw a cup open to the wind: stripes appear and the page says "Don't rely on this one". Another one: a solver said "ALL DONE" and had returned zeros everywhere; a check with a known exact answer caught it.

**Built with:** JAX, OpenFOAM, SU2, FEniCSx, Elmer, Gmsh, Docker, Python. Page in plain HTML.

**Zip:** `dist/fast-physics.zip`, 14.4 MB. First start downloads about 120 MB (JAX, NumPy, SciPy); it took 4.5 minutes here. No graphics card needed. Port 8046.

**Files here:** `demo.json` (real results, the worst cases and false alarms included), `shots/` (1600x1000, one phone picture).
