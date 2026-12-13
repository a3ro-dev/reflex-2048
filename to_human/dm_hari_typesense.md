# dm to hari (harisaran g, ML & search, typesense)

linkedin: https://www.linkedin.com/in/harisaran-g/ (confirm it's him before sending)

## connection note (under 300 chars)

hi hari, i built a 14.5M transformer that plays 2048 with no search, one forward pass per move, distilled from an expectimax teacher for $8.72. its value head failed in a very search-shaped way (good pointwise, can't rank). would love a search person's take.

## dm (once connected)

hi hari, i'm akshat. i trained a small transformer that plays 2048 with no search at all: one forward pass per move, 14.5M params, distilled from a depth-4 expectimax teacher on one rented A100 for $8.72. kind of a system-one model, it just looks and moves.

it averages 164k, which is about a quarter of its teacher, so it's a cheap data point, not a record.

the part i think you'd find interesting is the failure. the value head tracks the return across a game well (0.88 log-space correlation on held-out boards), but when i used it for 1-ply search the score dropped to 4,189. it can't rank the four afterstates of a single move. good pointwise, useless listwise, which feels like a problem search people have already thought hard about.

the second one i still can't explain: DAgger with correct teacher labels collapsed play from 56k to 4k while held-out agreement stayed flat at ~87%.

repo and write-up: https://github.com/a3ro-dev/reflex-2048

if you have 10 minutes sometime, i'd really like your read on the ranking thing. no pressure either way.
