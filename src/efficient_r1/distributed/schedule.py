"""S0 assigns one complete prompt group to each worker per synchronous round."""


def rank_rows(draw: list[dict], rank: int, world_size: int, rounds: int) -> list[dict]:
    if world_size < 1 or not 0 <= rank < world_size or rounds < 1 or len(draw) != world_size * rounds:
        raise ValueError("Need exactly one complete prompt per rank and round")
    if (len({row["id"] for row in draw}) != len(draw)
            or any(row["task"] != "countdown" or row["split"] != "train" for row in draw)):
        raise ValueError("S0 requires distinct Countdown training prompts")
    return draw[rank::world_size]
