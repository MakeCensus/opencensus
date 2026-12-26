"""Person model: generates the modelled attributes. A stub for now.

The plan is a pretrained conditional VAE from the robin project, loaded from a
bundle and sampled given each person's LA, household and other members.
"""

import pandas as pd

MODELS = ("none", "cpvae")


def check_model(model: dict) -> None:
    """Fail before the long steps if the model cannot be used."""
    if model["type"] not in MODELS:
        raise ValueError(f"model: '{model['type']}' is not one of {MODELS}")
    if model["type"] == "cpvae":
        raise NotImplementedError("model: cpvae is not connected yet; use none")


def generate(people: pd.DataFrame, modelled: list[str], model: dict) -> pd.DataFrame:
    """Return people with the modelled columns replaced by generated values.

    With model none, people keep the values of the real person they were sampled from.
    """
    check_model(model)
    return people
