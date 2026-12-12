"""Nonlinear forms (mirrors :mod:`skfem.autodiff`).

skfemx linearises nonlinear forms by symbolic differentiation of the form's
expression DAG in Rust rather than with dual numbers; the API is the same.
"""
from ..forms import NonlinearForm

__all__ = ["NonlinearForm"]
