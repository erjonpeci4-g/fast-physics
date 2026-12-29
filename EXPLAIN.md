# Fast Physics, explained

## The idea
Put a small warm part, 1 millimetre across, in a gentle wind. Air bends around it and carries its heat away. A simulation can work this out by cutting the space into thousands of small triangles and solving the laws of motion and heat in each one. That takes seconds to a minute per shape here, and hours for real industrial cases.

I ran 573 such simulations and trained a neural network to look at a shape and a wind speed and paint the answer directly. The network can be wrong, so it also says when not to believe it.

## The tools, and why each one was needed
- **OpenFOAM** works out how the air moves. It produced the examples the network learned from.
- **SU2** also works out how air moves, but was written by other people in another way. If two independent programs agree, the examples are probably right.
- **FEniCSx** works out the heat, using the wind from OpenFOAM.
- **Elmer** works out the same heat again, as the independent check.
- **Gmsh** cuts the space into triangles.
- **JAX** is Google's library for fast maths on a graphics card. The network and its training are written in it.
- **Docker** keeps all these programs in sealed boxes with fixed versions, so the work can be repeated.

## What I built
1. **Shapes.** 585 cases: shape plus wind speed. 12 never settled to a steady picture and were left out and counted.
2. **Checks of the solvers.** Problems with a known exact answer, and a published one (a round part in the wind). Then 75 of my own cases with both pairs of solvers. They differ by 0.42% in wind and 0.05% in heat. No network can be judged more finely than that.
3. **Simple methods first.** Copying the nearest known case is off by 7.3%. A smooth statistical fit is off by 4.5%. The network had to beat that.
4. **The network.** A U-Net: it shrinks the picture step by step to see the whole flow, then grows it back to paint details. It has 1.8 million adjustable numbers and trains in about 6 minutes.
5. **The warning.** Three networks, started from different random numbers, answer the same question, each also for the mirror image. Where they agree, they have learned something. Where they disagree, they are guessing. How much disagreement is too much was set on shape families hidden from the networks.
6. **The app.** Draw a shape, set the wind and the temperature.

## How it was tested
The test shapes are new, and 6 of the 11 families (wings, crosses, stars, arrows and so on) never appeared in training. Some wind speeds lie outside the range it trained on. I fixed every setting, saved them, and scored once.

| 157 test cases | Wind error | Heat error |
|---|---|---|
| Nearest known case | 7.3% | 2.8% |
| Smooth fit | 4.5% | 0.69% |
| **Network** | **0.85%** (worst 3.5%) | **0.44%** (worst 1.3%) |

None of the 157 answers was bad (more than 5% off), so this test could not show whether the warning works. I then made 72 nasty cases: cups, spirals, combs, needles. 26 answers were bad and all 26 were flagged. 26 good ones were flagged too. The worst answer it called trustworthy was off by 3.0%. Both sets hold only shapes whose air settled: 8 test cases and 3 nasty ones never did, had no answer to compare with, and were left out.

**Speed, fairly.** On one processor core the full simulation takes 6.2 seconds, the network 0.76. But a coarse simulation with a quarter of the triangles takes only 2.4 seconds and is about as accurate as the network, so the honest gain is 3 times, not 8. On the graphics card the network takes 0.028 seconds. Against that stand 1.6 hours of simulations and 20 minutes of training, so it pays off after roughly a thousand shapes or more.

## What went wrong
- **A program that lied.** Elmer printed "ALL DONE" and returned zero everywhere. The check with a known answer caught it at once.
- **A run that froze silently.** The simulations stopped at case 96 without an error. I noticed because no new file had appeared.
- **Unstable training, provoked on purpose.** Training was calm, so I raised the learning rate (the size of each correction) six times to see what breaks. The error measure jumped to 18 billion, then came down again and looked healthy, but the network was far worse. The cause was the learning rate. Limiting the size of each correction ("clipping") reduces the damage; a lower rate removes the cause.

## Limits
Flat 2D shapes, 1 mm, slow steady wind. No turbulence, no 3D, no warm air rising by itself, no wind that swings behind the part. From about 0.46 m/s the air behind some shapes does swing. The network cannot see that, and the warning mostly misses it too (4 of 15 cases), so from 0.5 m/s the app says of every drawn shape "Right only if the air stays steady". Everything is compared with simulations, never with a real measurement.

## Ten questions you may be asked
1. **Why use a network if you can simulate?** For trying many shapes quickly. The few good ones should then be simulated properly.
2. **How do you know the training data is right?** Known exact answers, published values, finer meshes, and a second independent solver for both wind and heat.
3. **How did you avoid leakage?** All speeds of one shape stay in the same group, 6 families are only in the test, and a test in the code checks that no two groups share a shape.
4. **What is the baseline?** The nearest known case, and a tuned smooth fit (PCA with kernel ridge regression). The network beat the fit on all 157 cases.
5. **Is it really faster?** On the same processor core, 3 times faster than a coarse simulation of similar error and 8 times faster than the full one. On a graphics card about 87 and 220 times, but that compares different hardware. Making the data cost two hours first.
6. **What does Re mean?** The Reynolds number: how strongly the air's motion beats its stickiness. Low is smooth like honey, high becomes turbulent. Here it is 3 to 44.
7. **How does the warning work, and does it?** Networks that disagree are guessing. It caught all 26 bad answers of 72 hard ones, and wrongly doubted 26 of 46 good ones. It prefers to be careful. It does not detect air that swings: that is outside these numbers.
8. **What did you do about unstable training?** I provoked it, tested each protection alone and together with two random starts each, and found the learning rate was the cause.
9. **Can someone repeat this?** Yes: fixed versions, fixed random numbers, one script. A second training gave the same error (0.56%), and its answers were 0.18% apart, not identical, because the graphics card adds numbers in a varying order.
10. **What would you do next?** Simulate the shapes the warning flags, add them to the training, and see if they stop being flagged. After that, wind that swings with time.
