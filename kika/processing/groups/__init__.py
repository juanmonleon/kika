"""Averages of nuclear data per energy group, for any structure and weight.

Everything is an integral of a weight times data over a group, delivered with its
error and with the state of the group, and an average is a quotient of two of them.
"""
from .integrals import GroupIntegrals, GroupState, ReactionRate, checked_structure, cross_section_groups, factor_groups
from .weights import Weight

__all__ = ["GroupIntegrals", "GroupState", "ReactionRate", "Weight", "checked_structure", "cross_section_groups",
           "factor_groups"]
