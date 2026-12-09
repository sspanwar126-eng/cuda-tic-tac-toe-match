# CUDA Tic-Tac-Toe: Parallel Candidate Move Scoring

Two simple computer players compete at tic-tac-toe. On each turn, a player builds nine candidate board states and scores all possible moves together with PyTorch tensor operations on an NVIDIA GPU. The player chooses a winning move when available; otherwise it blocks an opponent's immediate win, then uses a small square preference to break ties. A host-side referee checks legality, applies each chosen move, detects wins, and writes a JSON record.

## Why this project

I am interested in GPU computing for practical signal and image workloads. This project is a compact, visible way to explore the same core idea: express many independent candidate calculations as a batch, move that batch to GPU memory, and run tensor operations in parallel. The search space is intentionally small, so this is a learning demonstration rather than a claim that the GPU makes tic-tac-toe faster than a CPU.

## GPU work

`Player.choose` creates a 9-by-9 candidate tensor on the selected CUDA device. Each row represents a hypothetical move. Indexing against the eight winning lines checks the candidates in parallel; tensor masks suppress occupied squares, and `argmax` selects the highest-scoring legal move. Immediate wins score highest, followed by blocks of the opponent's immediate win, followed by the documented square preference. The Python referee handles alternating turns, board state, terminal detection, printing, and JSON output. CUDA is used for candidate state construction, line evaluation, masking, and scoring. Each move synchronizes when its selected index is copied back to Python.

This code uses PyTorch CUDA operations rather than a hand-written `.cu` kernel. Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver; the official installer selector is at [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). The CUDA wheel supplies the user-space runtime libraries; an NVIDIA GPU driver is also required. Check that PyTorch sees the GPU with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.

## Requirements

- NVIDIA GPU and compatible driver
- Python 3.10 or newer
- CUDA-enabled PyTorch (choose the build appropriate for the machine at the official PyTorch install page)

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA-enabled PyTorch command selected by the official selector.
python game.py --output artifacts/match.json --device cuda:0 --seed 0
```

`--output` chooses where to save the JSON match; `--device` chooses an available CUDA device; and `--seed` records a reproducibility value (the present move policy is deterministic). `python game.py --help` lists these options. A CPU fallback is intentionally not provided, so a missing CUDA setup fails with a clear message.

## Build and execution support

This is Python with PyTorch and does not require a separate C++/CUDA compilation step. `run.ps1` checks the environment and starts a match. `requirements.txt` documents the Python package dependency, but select/install the CUDA-specific PyTorch wheel using the official selector because the correct wheel depends on the machine and driver. `artifacts/match.json` and `artifacts/run.log` are examples of execution evidence from a prior run on an NVIDIA GeForce RTX 4060 Laptop GPU. `gpu-tic-tac-toe.mp4` is the associated narrated demonstration. These files document the earlier run; rerun the command above to produce fresh evidence for your own environment.

## Repository layout

- `game.py` — CUDA tensor move scoring, host referee, CLI, and JSON output
- `run.ps1` — environment check and match launcher
- `requirements.txt` — Python dependency declaration
- `artifacts/` — prior GPU match record and console log
- `gpu-tic-tac-toe.mp4` — narrated project demonstration
- `PRESENTATION.md` — 5–10 minute presentation outline and speaking notes
- `SUBMISSION.md` — short course submission description and links

## Limitations and next steps

The candidate batch is tiny and GPU launch/synchronization overhead dominates; the point is to demonstrate batched GPU evaluation, not benchmark performance. Both players currently use the same GPU, even when a second GPU exists. A useful next step would compare this vectorized scorer with a CPU reference over a larger generalized board, then report throughput and correctness across many independently generated positions.

## License and attribution

Project code and written materials are provided under the MIT License. PyTorch is a third-party dependency under its own license. The narrated MP4 and match JSON are preserved as project evidence from the earlier RTX 4060 run.

