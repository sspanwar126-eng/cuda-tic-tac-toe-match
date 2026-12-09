"""Run two simple CUDA-backed tic-tac-toe players against each other."""

import argparse
import json
from pathlib import Path

import torch

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
         (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
PREFERENCES = ((2, 1, 2, 1, 3, 1, 2, 1, 2),
               (3, 1, 3, 1, 2, 1, 3, 1, 3))


class Player:
    """Scores every legal move as a batch of GPU tensor operations."""

    def __init__(self, mark, device, preference):
        self.mark = mark
        self.device = torch.device(device)
        self.lines = torch.tensor(LINES, dtype=torch.long, device=self.device)
        self.bonus = torch.tensor(preference, dtype=torch.int32, device=self.device)

    def choose(self, board):
        state = torch.tensor(board, dtype=torch.int32, device=self.device)
        move_indices = torch.arange(9, device=self.device)
        candidates = state.unsqueeze(0).expand(9, -1).clone()
        candidates[move_indices, move_indices] = self.mark
        line_values = candidates[:, self.lines]
        makes_win = (line_values == self.mark).all(dim=2).any(dim=1)
        makes_block = (candidates[:, self.lines] == -self.mark).all(dim=2).any(dim=1)
        scores = (100 * makes_win.to(torch.int32)
                  + 10 * makes_block.to(torch.int32) + self.bonus)
        scores = scores.masked_fill(state != 0, -1)
        return int(scores.argmax().item())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run two move-scoring CUDA players and save a match record.")
    parser.add_argument("--output", type=Path, default=Path("match.json"),
                        help="JSON output path (default: match.json)")
    parser.add_argument("--device", default="cuda:0",
                        help="CUDA device used by both players (default: cuda:0)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Recorded seed for reproducibility; move rules are deterministic")
    return parser.parse_args()


def play(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and NVIDIA GPU are required")
    device = torch.device(args.device)
    if (device.type != "cuda"
            or device.index is not None
            and device.index >= torch.cuda.device_count()):
        raise ValueError(f"Unavailable CUDA device: {args.device}")
    torch.manual_seed(args.seed)
    players = [Player(1, device, PREFERENCES[0]),
               Player(-1, device, PREFERENCES[1])]
    board, moves = [0] * 9, []
    for turn in range(9):
        player = players[turn % 2]
        move = player.choose(board)
        if board[move]:
            raise RuntimeError("Illegal move selected")
        board[move] = player.mark
        moves.append({"square": move + 1, "board": board.copy()})
        print(f"Turn {turn + 1}: {player.device} square {move + 1}")
        cells = [{1: "X", -1: "O", 0: "."}[v] for v in board]
        print("\n".join(" ".join(cells[i:i + 3]) for i in (0, 3, 6)))
        if any(all(board[i] == player.mark for i in line) for line in LINES):
            result = ("X" if player.mark == 1 else "O") + " wins"
            break
    else:
        result = "Draw"
    record = {"devices": [str(p.device) for p in players],
              "gpu": torch.cuda.get_device_name(device), "seed": args.seed,
              "moves": moves, "result": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(result)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    play(parse_args())

