# Course Submission

## Project Title

CUDA Tic-Tac-Toe: Parallel Candidate Move Scoring

## Code repository

https://github.com/sspanwar126-eng/cuda-tic-tac-toe-match

## Proof of execution artifacts

The repository's `artifacts/` directory contains the match JSON and console log from the recorded run on an NVIDIA GeForce RTX 4060 Laptop GPU. The repository also includes `gpu-tic-tac-toe.mp4`, the narrated demonstration associated with that run.

## Code Project Description

I built a small CUDA application in which two deterministic players compete at tic-tac-toe. My goal was to make GPU parallelism easy to see: for every turn, the program creates one hypothetical board for each possible square and evaluates those candidate boards together using PyTorch CUDA tensor operations. The CPU referee applies the selected move, checks for a win, displays the board, and stores the full match record as JSON.

The main lesson was how to express independent work as batched tensor operations and keep intermediate state on the GPU. The project also illustrates a limitation: a nine-move board is far too small to benefit from GPU throughput, because launch and synchronization overhead can dominate. The match ended in a draw on the RTX 4060 Laptop GPU, and the repository contains the earlier run's device record, moves, output video, and instructions for reproducing it. A next step would generalize the board and benchmark larger batches against a CPU implementation.

## Project Presentation/Demonstration

The repository includes a 5–10 minute presentation outline in `PRESENTATION.md` and the narrated demonstration file `gpu-tic-tac-toe.mp4`. Course presentation URL: **Upload the video and insert its share URL here.**

