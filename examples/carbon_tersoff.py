"""A carbon potential that needs nothing beyond ASE, for trying BGE out.

Tersoff form with the optimised graphene parameters of Lindsay and Broido,
Phys. Rev. B 81, 205441 (2010).  Use a better model for real work.
"""
from ase.calculators.tersoff import Tersoff, TersoffParameters


def make_calculator():
    c = TersoffParameters(m=3.0, gamma=1.0, lambda3=0.0, c=38049.0, d=4.3484, h=-0.930, n=0.72751, beta=1.5724e-7,
                          lambda2=2.2119, B=430.0, R=1.95, D=0.15, lambda1=3.4879, A=1393.6)
    return Tersoff({("C", "C", "C"): c})
