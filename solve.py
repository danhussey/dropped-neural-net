"""Pair the shuffled layers and replay the two final annealing phases."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F


EXPECTED_SHA256 = "093be1cf2d24094db903cbc3e8d33d306ebca49c6accaa264e44b0b675e7d9c4"
CHECKPOINT = Path(__file__).with_name("start_order.json")


def load_pieces(data_dir):
    return {
        index: torch.load(
            data_dir / "pieces" / f"piece_{index}.pth",
            weights_only=True,
            map_location="cpu",
        )
        for index in range(97)
    }


def pair_pieces(pieces):
    up = sorted(i for i, layer in pieces.items() if layer["weight"].shape == (96, 48))
    down = sorted(i for i, layer in pieces.items() if layer["weight"].shape == (48, 96))
    final = [i for i, layer in pieces.items() if layer["weight"].shape == (1, 48)]
    if len(up) != 48 or len(down) != 48 or len(final) != 1:
        raise ValueError("Unexpected layer shapes")
    up_vectors = torch.stack([F.normalize(pieces[i]["weight"], dim=1) for i in up])
    down_vectors = torch.stack([F.normalize(pieces[i]["weight"].T, dim=1) for i in down])
    scores = torch.einsum("ihd,jhd->ij", up_vectors, down_vectors) / 96
    best_down = scores.argmin(dim=1).tolist()
    if len(set(best_down)) != len(down):
        raise ValueError("The minimum cosine scores did not produce a one-to-one pairing")
    return {i: down[j] for i, j in zip(up, best_down)}, final[0]


def make_dataset(rows, indices):
    inputs = [[float(rows[i][f"measurement_{j}"]) for j in range(48)] for i in indices]
    targets = [[float(rows[i]["pred"])] for i in indices]
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def original_split(n_rows):
    """Reproduce the training rows and reserve the final 1,000-row check."""
    all_rows = list(range(n_rows))
    training = random.Random(20261202).sample(all_rows, 128)
    excluded = set(training)
    for seed, size in [(77881, 256), (6732, 2000), (135791, 2000)]:
        available = [i for i in all_rows if i not in excluded]
        excluded.update(random.Random(seed).sample(available, size))
    pool = [i for i in all_rows if i not in excluded]
    random.Random(77454).shuffle(pool)
    return training + pool[:512], pool[4012:5012]


def forward(inputs, order, partners, pieces, final_index):
    for up_index in order:
        up = pieces[up_index]
        down = pieces[partners[up_index]]
        hidden = F.relu(F.linear(inputs, up["weight"], up["bias"]))
        inputs = inputs + F.linear(hidden, down["weight"], down["bias"])
    final = pieces[final_index]
    return F.linear(inputs, final["weight"], final["bias"])


def permutation(order, partners, final_index):
    return [piece for up in order for piece in (up, partners[up])] + [final_index]


def solution_hash(order):
    return hashlib.sha256(",".join(map(str, order)).encode()).hexdigest()


def anneal(start, evaluate, *, seed, steps, start_temp, end_temp,
           insertion_probability, improvement_threshold, is_solution):
    rng = random.Random(seed)
    current = best = list(start)
    current_cost = best_cost = evaluate(current)
    for step in range(steps):
        temperature = start_temp * (end_temp / start_temp) ** (step / (steps - 1))
        left, right = rng.sample(range(len(current)), 2)
        proposal = current.copy()
        if rng.random() < insertion_probability:
            proposal.insert(right, proposal.pop(left))
        else:
            proposal[left], proposal[right] = proposal[right], proposal[left]

        cost = evaluate(proposal)
        change = cost - current_cost
        if change <= 0 or rng.random() < math.exp(-change / temperature):
            current, current_cost = proposal, cost
            if cost < best_cost - improvement_threshold:
                best, best_cost = proposal, cost
                if cost < 1e-10 and is_solution(best):
                    return best, best_cost, step + 1
    return best, best_cost, steps


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Extracted Jane Street archive")
    args = parser.parse_args()
    torch.set_num_threads(4)
    pieces = load_pieces(args.data_dir)
    partners, final_index = pair_pieces(pieces)
    with (args.data_dir / "historical_data.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    train_rows, test_rows = original_split(len(rows))
    train_x, train_y = make_dataset(rows, train_rows)
    test_x, test_y = make_dataset(rows, test_rows)
    start = json.loads(CHECKPOINT.read_text())
    if sorted(start) != sorted(partners):
        raise ValueError("Checkpoint must contain every up-projection exactly once")

    def evaluate(order):
        predictions = forward(train_x, order, partners, pieces, final_index)
        return (predictions - train_y).square().mean().item()

    def is_solution(order):
        return solution_hash(permutation(order, partners, final_index)) == EXPECTED_SHA256

    print(f"Starting training MSE: {evaluate(start):.9g}", flush=True)
    best, cost, attempts = anneal(
        start, evaluate, seed=39387, steps=6000, start_temp=0.0015,
        end_temp=5e-7, insertion_probability=0.25, improvement_threshold=1e-10,
        is_solution=is_solution,
    )
    print(f"Phase 1: {attempts:,} proposals, training MSE {cost:.9g}", flush=True)
    best, cost, attempts = anneal(
        best, evaluate, seed=88371, steps=7000, start_temp=2e-5,
        end_temp=1e-9, insertion_probability=0.35, improvement_threshold=1e-12,
        is_solution=is_solution,
    )
    print(f"Phase 2: {attempts:,} proposals, training MSE {cost:.9g}", flush=True)
    test_predictions = forward(test_x, best, partners, pieces, final_index)
    print(f"Held-out MSE: {(test_predictions - test_y).square().mean().item():.9g}")
    answer = permutation(best, partners, final_index)
    print(",".join(map(str, answer)))
    print(f"SHA-256: {solution_hash(answer)}")
    if not is_solution(best):
        raise SystemExit("The replay did not reproduce the published answer on this runtime.")


if __name__ == "__main__":
    main()
