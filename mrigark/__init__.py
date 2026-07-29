"""MRI-GARK prototype: multirate infinitesimal GARK tableaux, symbolic order
verification, and a reference numpy integrator. Pure Python, no Firedrake."""
from .tableaux import (
    MRIGARKTableau,
    ERK22a, ERK22b, ERK33a, ERK45a, IRK21a, ESDIRK34a, ESDIRK46a,
    ALL_TABLEAUX,
)

__all__ = [
    "MRIGARKTableau",
    "ERK22a", "ERK22b", "ERK33a", "ERK45a", "IRK21a", "ESDIRK34a", "ESDIRK46a",
    "ALL_TABLEAUX",
]
