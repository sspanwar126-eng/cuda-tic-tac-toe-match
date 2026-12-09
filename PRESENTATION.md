# 5–10 Minute Project Presentation

## Title

CUDA Tic-Tac-Toe: Scoring Candidate Moves in Parallel

## Suggested recording: 6–7 minutes

1. **Motivation (45 seconds).** Introduce the course goal: use GPU execution for independent work. Explain the personal interest in making GPU concepts concrete and visible.
2. **Problem (45 seconds).** Two deterministic players take turns. A candidate move can be evaluated independently from the other eight candidates; the host referee maintains a single legal board.
3. **GPU technique (90 seconds).** Show `Player.choose` in `game.py`. Explain the 9-by-9 candidate tensor, its placement on CUDA, indexing across the eight winning lines, tensor scoring, legal-move mask, and `argmax` selection. Note that this uses PyTorch CUDA operations rather than a custom CUDA kernel.
4. **Execution (90 seconds).** Show the command `python game.py --output artifacts/match.json --device cuda:0 --seed 0`, the `--help` output, and the narrated video. Point out the device name and nine recorded moves in the JSON evidence. Explain that the checked-in record/video document the prior RTX 4060 Laptop GPU run.
5. **Results and lessons (60 seconds).** Show the final board and draw. Explain that the board is too small to expect a speedup: kernel launch and synchronization costs outweigh this tiny batch. The lesson is how independent work maps to a GPU and where the host/GPU boundary appears.
6. **Challenges and next steps (45 seconds).** Mention device setup and choosing a matching CUDA PyTorch wheel. Discuss benchmarking larger generalized boards and comparing correctness against a CPU reference as future work.

## Recording checklist

- Keep the presentation between 5 and 10 minutes.
- Show the source, a run command, GPU identity, console output, and saved JSON result.
- Explain the project goal, GPU technique, challenges, result, and one next step.
- Upload the recording to a public or reviewer-accessible video URL, then place that URL in `SUBMISSION.md` and the course submission form.

