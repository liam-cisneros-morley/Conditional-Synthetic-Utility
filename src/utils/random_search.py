import math
import random


def sample_space(space: dict, rng: random.Random) -> dict:
    params = {}
    for key, value in space.items():
        if isinstance(value, dict) and "log_uniform" in value:
            lo, hi = value["log_uniform"]
            params[key] = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        elif isinstance(value, list):
            params[key] = rng.choice(value)
        else:
            params[key] = value
    return params

