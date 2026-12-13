draft, not posted. linkedin post for reflex-2048.

i spent $8.72 of rented GPU time training a small transformer to play 2048, and the most useful thing it taught me was where my metrics lied.

the setup: a 14.5M-parameter model reads the board and picks a move in one forward pass, no search. it learns by copying an expectimax engine (macroxue/2048-ai) across about 460M of its decisions. on 10,000 fresh games it averages 164k points, reaches the 2048 tile in 96.6% of them and 32768 in 3.9%. it runs at 9 ms a move on a laptop cpu.

that is well short of the field. the best published search-free agents sit at 413k and 605k, and my model scores about a quarter of the engine it learned from. i'm putting it out as a cheap, honest data point, not as a result to beat.

the part worth reading is what broke. the standard fix for a copied policy drifting off course is DAgger: let the student play, have the teacher label the positions it actually reaches, and train on those. i did it, and greedy play fell from 56,652 to 4,188. meanwhile held-out agreement with the teacher stayed near 87% and calibration looked fine. every offline number said the model was healthy. i checked the labels and the game code and both were correct. i still haven't isolated the cause.

the calibration has a similar catch. on the teacher's own boards the model's probabilities are honest. on boards it reaches by itself, it reports 88% confidence and agrees with the teacher 61% of the time.

so the lesson i'm keeping is narrow. for a long-horizon task, offline agreement and calibration are cheap to measure and easy to trust, and they missed a 93% collapse that a few minutes of actual play caught. i'll be running games much earlier next time.

code, weights, the eval files and a short paper with the negative results are on github: github.com/a3ro-dev/reflex-2048

the compute for this came from runpod credits that [tag Pranav Ramakrishnan here] gave me. thank you, it would not have happened otherwise.
