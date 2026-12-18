from pathlib import Path
import numpy as np
import torch

class TokenBatcher:
    def __init__(
        self,
        split="train",
        context_length=2048,
        batch_size=4,
        weights=(0.45, 0.40, 0.15),
        seed=42,
        data_root = None
    ):
        if split not in ("train", "validation"):
            raise ValueError("Only train and validation are supported here")

        if context_length < 1 or batch_size < 1:
            raise ValueError("Context length and batch size must be positive")

        self.split = split
        self.context_length = context_length
        self.batch_size = batch_size
        self.categories = ("math", "ml", "english")

        self.weights = np.asarray(weights, dtype=np.float64)

        if (
            len(self.weights) != 3
            or np.any(self.weights < 0)
            or not np.isclose(self.weights.sum(), 1.0)
        ):
            raise ValueError("Subject weights must be nonnegative and sum to 1")

        self.rng = np.random.default_rng(seed)

        root = (
           Path(data_root)
           if data_root is not None
           else Path("lifelm_v02_week_3/data/tokenized_v02")
        ) 

        self.streams = {
            category: np.memmap(
                root / category / f"{split}.bin",
                dtype="<u2",
                mode="r"
            )
            for category in self.categories
        }

        for category, tokens in self.streams.items():
            if len(tokens) <= context_length:
                raise ValueError(f"Not enough tokens in {category}")

    def next_batch(self):
        inputs = []
        targets = []
        chosen_categories = []

        T = self.context_length

        for _ in range(self.batch_size):
            category = self.rng.choice(
                self.categories,
                p=self.weights
            )

            tokens = self.streams[category]

            start = int(
                self.rng.integers(0, len(tokens) - T)
            )

            x_ids = np.array(
                tokens[start : start + T],
                dtype=np.int64
            )

            y_ids = np.array(
                tokens[start + 1 : start + T + 1],
                dtype=np.int64
            )

            inputs.append(torch.from_numpy(x_ids))
            targets.append(torch.from_numpy(y_ids))
            chosen_categories.append(category)

        self.last_categories = tuple(chosen_categories)

        x = torch.stack(inputs)
        y = torch.stack(targets)

        return x, y