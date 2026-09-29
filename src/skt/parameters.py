"""Définition des paramètres du système."""

class SKTParameters:
    r"""Paramètres physiques du système SKT
    Modèle :
        -d_2 \Delta v = v(a_2 - c_2 v) - b_2 \tau
        \int_0^1 [a_1 / v - b_1 \tau / v^2 - c_1] dx = 0
    """

    a1: float = 4.
    b1: float = 1.
    c1: float = 6.
    a2: float = 1.
    b2: float = 1.
    c2: float = 1.
    d2: float= 0.101321183642337771443879463208

