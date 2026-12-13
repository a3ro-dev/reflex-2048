# Product

<!-- impeccable:product-schema 1 -->

> Inferred from the project handoff and the user's standing instruction to ask nothing that can be defaulted. Facts marked (inferred) were not confirmed in an interview.

## Platform

web

## Users

- **Akshat (a3ro-dev), the researcher running the experiment.** Checks a single live training run from a laptop or phone while it burns a hard $10 RunPod budget. The job each time: is the run healthy, is the model getting better at 2048, how much money and time is left, and is any part of the pipeline idle or broken.
- **People Akshat shares the public URL with** (inferred): ML-literate followers on X/LinkedIn who open the link once to watch a transformer learn 2048 live.

## Product Purpose

Reflex-2048 trains a small transformer to play 2048 with one forward pass per move and no search at inference, by distilling an expectimax + lookup-table teacher (macroxue/2048-ai) and correcting it with DAgger. The dashboard is the live instrument for that one run: training metrics, evaluation games, teacher self-play, machine utilisation and spend, in one page served from the pod.

Success: at a glance the user knows whether to intervene; a stranger understands what is being trained and how good it is right now, honestly.

## Positioning

The only number that matters is the pure-policy evaluation score (mean, median, tile rates) measured on fresh games, set against honest references: best published no-search agent ~309k mean (Guei et al. 2021); search programs 625k to 772k; human no-undo record 1,314,064. No cherry-picked games, no claimed records that were not measured.

## Operating Context

- One RunPod pod: 1x A100 80GB, 32 vCPU container (CFS quota 27.2 cores), 251 GB memory limit, 60 GB overlay disk. $1.79/hr, hard cap $10; a watchdog writes `/root/runs/budget.json`, raises `WRAP_UP` at $9.50 and stops the pod at $9.85.
- Processes: ~30 teacher self-play workers (`2048b -d 3`, CPU), trainer (GPU), evaluator `--watch` (GPU), DAgger collector + teacher labellers, dashboard `server.py` (stdlib, :8000) behind nginx :8080, public at the RunPod proxy URL.
- Data the page reads: `train.jsonl` (step, ce, vloss, entropy, grad_norm, lr, samples/s, dataset, dagger, train_acc, val_acc/ece/brier/nll, dval_*), `eval.jsonl` (games, mean/median/max score, rate_2048..65536, moves/s, best_board, step), `live.json` (best live board, score, moves, alive), `budget.json`, teacher `.bin` files (32-byte records, end-of-game markers carry final scores).
- Viewed on a laptop (Windows) and a phone, polled every 3 s, for ~5 hours.

## Capabilities and Constraints

- Static single-file `dashboard/index.html` + stdlib `dashboard/server.py`; no build step, no frameworks, no external JS.
- Must show every metric the user asked for: all training metrics, cost structure and burn, GPU/CPU/RAM, teacher stats, architecture diagram, live game.
- `?demo` renders synthetic data for offline review; it must be labelled synthetic.

## Brand Commitments

- Binding aesthetic from the user: **dither graphs/elements and algorithmic ASCII art**.
- Name: Reflex-2048. Voice: lower-case-friendly, first-principles, honest about uncertainty (a3roxyz voice).

## Evidence on Hand

- Real: the live run's logs (once training starts), teacher self-play data (~234M states at 10:00 UTC), published reference numbers in `literature/survey.md`.
- Absent, must not be fabricated: any evaluation result, any record claim, any score not measured by this run.

## Product Principles

1. The eval score on fresh games is the headline; everything else explains it.
2. Money and time left are always visible, never buried.
3. Honest references, no cherry-picking, synthetic data labelled as such.
4. An idle or broken part of the pipeline should be obvious within a second.
