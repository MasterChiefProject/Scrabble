# Results

Copied from `runs/` (git-ignored) on rcs-gpu2 so they can be pulled elsewhere.

- `vs-sim.txt`: match results against Quackle championship (`quackle-sim`), Macondo and MAGPIE, one line per run
  (win rate with 95% interval, point margin, games). `evidence.txt` and `confirm-fresh.txt`: the headline evidence runs.
  The other `*-quackle.txt` files are per-run checkpoint evaluations against Quackle's static player.
- `studies/midgame*.out`: mid-game disagreement / style study (td4 and warm start vs championship Quackle, 1,000 positions,
  `scripts/midgame_diagnose.py`); per-position records are `games/midgame*.jsonl`.
- `runs/<run>/`: each training run's config, environment and per-iteration metrics (`metrics.jsonl`, `metrics.csv`).
- `games/`: per-game (or per-position) records of every evaluation and study.
- `logs/`: compressed stdout/stderr of every run.
- `checkpoints/`: the networks the evidence relies on: `td4-iteration_0085.pt` (the agent in every match),
  `warm-pretrained.pt` (imitation of Quackle's static player, the warm start), `long-iteration_0020.pt` (long run).
- `scripts/`: the exact shell commands used for every run (seeds, settings).
- `report.html`: the write-up (also at the claude.ai artifact link).

Other checkpoints stay on rcs-gpu2 under `runs/<run>/checkpoints/`. `runs/save_records.sh` (copied to `scripts/`) refreshes this folder.
