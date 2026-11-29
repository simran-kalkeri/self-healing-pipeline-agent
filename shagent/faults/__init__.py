"""Fault injection: break a clean dataset in a known way and record what was broken."""

from shagent.faults.base import Dataset, GroundTruth
from shagent.faults.injectors import FAULTS, inject

__all__ = ["FAULTS", "Dataset", "GroundTruth", "inject"]
