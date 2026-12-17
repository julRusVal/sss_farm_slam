"""Object class ids used by the SMaRC side-scan sonar detectors (nadir:0 rope:1 buoy:2 pipe:3)."""
from enum import Enum


class ObjectID(Enum):
    NADIR = 0
    ROPE = 1
    BUOY = 2
    PIPE = 3
