# Reflex-2048 dashboard: direction

## Brief (self-authored from the handoff; the user chose the direction)

- **What:** the live instrument for one training run on a RunPod A100, public at the pod's proxy URL. Web app, Operate mode, single static file + stdlib server.
- **One job:** in one glance, is the run healthy, is the model getting better at 2048, and how much money and time is left. A stranger should understand what is being trained and how good it is, honestly.
- **Feel:** a chase under pressure, exact, outdoors.
- **Pinned by the user:** dither graphs/elements and algorithmic ASCII art.
- **Assets:** none but the run's own data. No image generation.

## Current (the look being replaced)

2048-game beige ground, Martian Mono + Doto dot-matrix display, gold accent, long scroll of uniform small multiples. Critique it earned: no hierarchy, uniform charts, a small sparse ASCII terrain, the first screen leads with a number that is not the interesting thing, no CPU/RAM. Keep list: every metric, budget burn, live best game, tile rates, honest reference lines, architecture diagram, teacher stats, `?demo`.

## Refused defaults

- Category default: the TensorBoard / W&B grid of identical line charts on white, the shadcn dashboard (KPI cards row), the dark dev tool (zinc + mono + cyan).
- The literal reading of the name: 2048's beige-and-gold tile palette (the old look).
- Paper Edition: cricket invites cream + forest green + red; refused by making the turf the ground and the pink ball the only accent.

## Concept

**Reflex-2048 is a run chase.** The teacher batted first and set a total; the student chases it with a fixed number of overs, and the overs are dollars. Every evaluation is an over: the worm climbs, the Manhattan stacks up, and the required rate tells you if the chase is still on.

Explorations: A (this, chosen), B demoscene release file (lost: dark mono reads as the dark dev tool face), C Emigre bitmap specimen (lost: paper + black + one accent is the overcorrection, and the score as a poster says nothing about the chase). Kept from C: one giant figure against small labels, hierarchy by scale. Kept from B: the ASCII terrain big enough to read.

Raises from the declined challengers (impeccable roll, seed:d27f1d325b490e00):
- *Botanical folio:* every training chart shares one registered x-axis and a fixed ground, so stages compare.
- *Orienteering map:* the pink is reserved for the active leg only: the latest value and the required pace.
- *Cassette j-card:* the budget is a fixed-length tape; every cost line is right-aligned against the cap and cannot overflow it.
- *Character goods catalog:* a process that is not running prints in grey dither with the word "stopped"; running ones print in chalk.

## Tokens

Colour (no light mode: the turf is the one ground; `color-scheme: dark` so controls match):

| Role | Value | Source |
|---|---|---|
| `--turf` | oklch(40% 0.08 152) | outfield, dark mowing stripe |
| `--turf-2` | oklch(43.5% 0.08 152) | outfield, light mowing stripe (120px bands) |
| `--chalk` | oklch(97% 0.01 120) | crease paint: text, lines, dither dots |
| `--chalk-2` | oklch(86% 0.03 140) | secondary text, 5:1+ on both stripes |
| `--rule` | oklch(62% 0.06 150) | hairlines, gridlines |
| `--ball` | oklch(82% 0.13 350) | the pink day-night ball: "now" and "needed" only |
| `--warn` | oklch(87% 0.14 85) | sightscreen amber: attention only, always with a word |
| `--grey` | oklch(66% 0.02 150) | stopped / idle |

Type:
- **Barlow Condensed** (700/800) for numerals and headings, because the chase is read in scoreboard figures: condensed, tabular, legible from across a room.
- **Barlow** (400/600) for UI text, the same superfamily so headings and labels share construction.
- Monospace (Cascadia Mono, Consolas, DejaVu Sans Mono) only inside the ASCII pieces, drawn per cell on canvas so metrics never break the grid.

Scale (px): 12 meta · 13 label · 14 body · 16 lead · 20 sub-head · 28 chart value / section head · 40 chase figures · clamp(72, 9vw, 136) the score.
Spacing: 4 8 12 16 24 40 64 104. Radius: 0 everywhere except the ball (circle). Grid: 12 columns, 28px gutters, content max 1680px.

## Richness

The run's own data drawn as 1-bit ordered dither (8x8 Bayer, 2px cells) in chalk on turf, and the best live board as an ASCII height field. Nothing decorative that is not data.

## Shell and density

Topbar shell, one page, comfortable density. Sections, each answering a question:
1. **The chase** (first screen): how good is it now, against what, and is the chase still on?
2. **The best live game**: what does it look like when it plays?
3. **How far it gets**: which tiles does it reach?
4. **Training**: is it learning, is it calibrated, is it healthy, is it fast?
5. **Money and machine**: what is it costing, is every part of the pod busy?
6. **Teacher**: how good is what it copies, how much data is there?
7. **How it is wired**: the pipeline, live.

## Signature

**The worm.** Score against dollars spent, with the teacher's total and the best published no-search agent as dotted lines, wrap-up and stop as stumps at $9.50 and $9.85, and a dashed pink line from the latest point to the target at wrap-up: the required rate. Trigger: a new evaluation lands. Frames: the worm extends to the new point (draw-on, 420ms, cubic-bezier(.2,.8,.2,1)), the pink ball rolls along it, the required line re-aims, the new Manhattan bar dithers in bottom-up (240ms). Reduced motion: the final frame, no movement.

Ambient: the ASCII terrain turns once every 40 s; paused off-screen and when the tab is hidden; still under reduced motion.

## Voice

Talks like a good commentator who also writes the code: plain, exact, numbers with units, no hype, says when something is not measured yet.

## Content

Top bar: `REFLEX-2048` · state word (`training` / `evaluating` / `waiting for teacher data` / `wrapping up` / `stopped` / `pod unreachable`) with a shape · `step 41,200 · 2h 41m in` · right: `$4.81 of $10` / `2h 54m left · wrap-up at $9.50`.

The chase:
- Score: `184,312` · `mean score, pure policy, no search` · `1,024 fresh games at step 41,000 · median 167,724 · best 520,193`.
- Three chase figures: `chasing 309,208` (best published no-search agent, Guei et al. 2021) · `teacher total 411,927` (expectimax d3 self-play, n games) · `needed per $ to wrap-up +26.7k` (pink).
- Worm caption: `Mean evaluation score against money spent.` Off-scale note: `human no-undo record 1,314,064 is off the top of this chart.`
- Empty: `No evaluation yet. The evaluator plays 512 fresh games on every new checkpoint.`

Live game: `Best live game` · `score 281,906 · move 13,204 · 212 of 1,024 games still alive` + the board.

How far it gets: six bars 2,048 to 65,536 with percentages of the latest evaluation.

Training groups: Learning (policy cross-entropy, held-out agreement teacher/DAgger, held-out NLL) · Honesty (calibration error, Brier) · Health (gradient norm, learning rate, entropy, value loss) · Speed and data (samples/s, teacher states, DAgger states).

Money and machine: tape $0–$10; lines right-aligned: rate $1.79/hr, spent, elapsed, to wrap-up, to stop, $ per +10k mean score. Machine: GPU util, GPU memory, CPU cores of 27.2 quota, RAM of 251 GB, disk of 60 GB, power, temperature. Processes: teacher workers, trainer, evaluator, DAgger, labellers, watchdog.

Teacher: games, states, mean, median, best, 32768 rate, 65536 rate; DAgger rounds and labelled states.

Wired: ASCII pipeline diagram with live counts.

Footer: sources for the reference numbers; `updated 3 s ago`; demo label when synthetic.
