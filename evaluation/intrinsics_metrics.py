"""Camera-ray angular error vendored from MapAnything.

Source:
    Repository: https://github.com/facebookresearch/map-anything
    File:       mapanything/utils/metrics.py
    Commit:     c845b8f4f6cde0c20aecd87573656c3f69f5b2b0 (2026-05-30)
    License:    Apache License 2.0

The single function below is copied verbatim apart from formatting. MapAnything
uses mean ray-direction angular error as its single-view camera-calibration
benchmark metric. TAPVid-MV constructs rays from its integer-center intrinsics
in ``evaluation/reconstruction_metrics.py``.
"""

import math

import torch

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.


def l2_distance_of_unit_ray_directions_to_angular_error(l2_distance):
    """Convert L2 distance between unit rays to angular error in degrees."""
    angular_error_radians = 2 * torch.asin(l2_distance / 2)
    angular_error_degrees = angular_error_radians * 180.0 / math.pi
    return angular_error_degrees
