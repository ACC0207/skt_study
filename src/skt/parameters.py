"""Définition des paramètres du système."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SKTParameters:
    r"""Paramètres physiques du SKT sur \Omega = (0, 1).

    Modèle :
        -d_2 \Delta v = v(a_2 - c_2 v) - b_2 \tau
        \int_0^1 [a_1 / v - b_1 \tau / v^2 - c_1] dx = 0

    Invariants :
        Tous les coefficients cinétiques doivent être strictement positifs.
    """

    a1: float
    b1: float
    c1: float
    a2: float
    b2: float
    c2: float
    d2: float

    def __post_init__(self) -> None:
        for field_name, value in self.__dict__.items():
            if value <= 0.0:
                raise ValueError(
                    f"Le paramètre {field_name} doit être strictement positif (reçu {value})."
                )