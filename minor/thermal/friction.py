"""Friction factors against the Reynolds number. Only their ratio to the design point is used."""


def pipe(reynolds: float) -> float:
    """Darcy factor of a smooth pipe: 64 / Re, or the Blasius law where that is larger."""
    return max(64 / reynolds, 0.3164 / reynolds**0.25)


# Taborek, ideal bank of tubes in a 30 degree (triangular) layout: from this Re, factor, power
_BANK = ((1e4, 0.372, -0.123), (1e3, 0.486, -0.152), (1e2, 4.570, -0.476), (10, 45.1, -0.973),
         (0, 48.0, -1.0))


def tube_bank(reynolds: float, pitch_ratio: float) -> float:
    """Factor for flow across a bank; Re with the tube diameter and the speed between tubes."""
    factor, power = next((b1, b2) for low, b1, b2 in _BANK if reynolds >= low)
    return factor * (1.33 / pitch_ratio) ** (7 / (1 + 0.14 * reynolds**0.5)) * reynolds**power
