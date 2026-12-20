"""Cutoff-relative swerve coordinates. No dependence on home/field origin or alliance."""
from dataclasses import replace
import math

from .converter import EGO_LAYOUT, COMMAND_LAYOUT
from .data import ReversibleNormalizer, wrap_angle

LOCAL_METHOD = "RWM-U-source/cutoff-nwu-v1"


def localize(state, origin):
    x, y, theta, *body = state
    c, s = math.cos(origin[2]), math.sin(origin[2])
    dx, dy = x-origin[0], y-origin[1]
    return (c*dx+s*dy, -s*dx+c*dy, wrap_angle(theta-origin[2]), *body)


def restore(state, origin):
    x, y, theta, *body = state
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return (origin[0]+c*x-s*y, origin[1]+s*x+c*y, wrap_angle(theta+origin[2]), *body)


def local_normalizer(records):
    # Positions and angles are displacements in a known metric frame. Use explicit
    # units rather than learning field coordinates or fitting repeated windows.
    rows = ((0., 0., 0., *r.values[3:]) for r in records if r.kind == "state")
    sn = ReversibleNormalizer.fit(rows, EGO_LAYOUT, split="train", min_scale=.01)
    return replace(sn, scales=(.1, .1, .1, *sn.scales[3:]))


def check_layout(state, action):
    if state != EGO_LAYOUT or action != COMMAND_LAYOUT:
        raise ValueError("cutoff frame requires the ordered ego6/body3 layouts")
