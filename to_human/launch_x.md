draft, not posted. x.com thread for reflex-2048.

1/
i trained a 14.5M-param transformer to play 2048 with one forward pass per move. no search. one rented A100, $8.72 total.

it averages 164k over 10,000 fresh games. that is not a record, and i want to say that before anything else.

2/
the bar, so nobody has to dig: the best search-free agent i could find self-reports 605k (2048former, 53M params, ~72 GPU-hours). the best published n-tuple agent is 413k. the teacher i distilled from does ~610k at depth 4.

mine is about a quarter of its teacher.

3/
what it does do: 96.6% of games reach 2048, 30% reach 16384, 3.9% reach 32768. 9 ms a move on my laptop cpu.

it agrees with the teacher on 93.6% of held-out boards. the gap is that one bad move in a 6,000-move game ends the game.

4/
the textbook fix for that is DAgger: let the student play, have the teacher relabel the boards it actually reaches, train on those.

i did that. greedy play went from 56,652 to 4,188.

5/
the part that bothers me: held-out agreement stayed at ~87% the whole time. calibration looked fine. every training graph i had said the model was healthy.

the labels checked out. the game code checked out. the only thing that noticed was playing games. i still don't know the cause.

6/
second miss: i tried a 1-ply lookahead over the model's value head. it scored 4,189. the head tracks the score across a whole game, but it can't tell the four moves of one turn apart.

7/
and the calibration story has a catch too. on the teacher's boards the probabilities are honest (ECE 0.006). on boards the model reaches by itself it says 88% sure and is right 61% of the time.

8/
weights, code, the 10k-game eval and a short paper are here. the negative results are in it, with numbers:
github.com/a3ro-dev/reflex-2048

if you know why DAgger would do this to a greedy policy, i'd like to hear it.

9/
thanks to [tag Pranav Ramakrishnan here] for the runpod credits that paid for all of this. it would not have happened otherwise.
