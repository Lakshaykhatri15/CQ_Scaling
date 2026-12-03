# Live Demo Instructions

## Before the presentation

1. **Test the demo** on the presentation machine:
   ```bash
   cd cq-scale
   uv run python scripts/live_demo.py --policy reactive_hpa --speed 20
   uv run python scripts/live_demo.py --policy cq_scale --speed 20
   uv run python scripts/live_demo.py --policy oracle --speed 20
   ```

2. **Record backup video** of all three runs using screen recording.
   Save as `slides/demo_backup.mp4`.

3. **Export static backup** — the E2 Pareto PDF is in
   `results/figures/e2_pareto.pdf`. Include it as a slide.

## During the presentation

1. Open a terminal in the `cq-scale/` directory.
2. Run: `uv run python scripts/live_demo.py --policy reactive_hpa --speed 15`
   - Point out the lag when traffic spikes.
3. Close the window, then run: `uv run python scripts/live_demo.py --policy cq_scale --speed 15`
   - Point out how CQ-Scale anticipates the spike.
4. Optionally show Oracle: `uv run python scripts/live_demo.py --policy oracle --speed 15`

## If the demo crashes

- Switch to the backup video immediately.
- Show the static E2 Pareto slide.
- Do not debug live.
