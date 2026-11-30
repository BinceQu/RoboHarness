"""Mixed-depth clicks must expose uncertainty without changing the estimator."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import tools.measure_points as measure
from tools.util.compact import compact


def measured(monkeypatch, depth, radius=3, world=(0, 0, 0.9)):
    result = Mock()
    ctx = SimpleNamespace(
        snapshots=SimpleNamespace(load=lambda *_: object()),
        world=SimpleNamespace(hold_action=lambda: "hold"),
    )
    point = Mock(return_value=(world, {}))
    monkeypatch.setattr(measure, "_current_snapshot", lambda _, snapshot: snapshot)
    monkeypatch.setattr(measure, "_snapshot_geometry", lambda _: (depth, None, None))
    monkeypatch.setattr(measure, "_point", point)
    monkeypatch.setattr(measure, "_set_result", result)
    assert list(measure.measure_points(ctx, "s", "image", [[500, 500]], radius)) == ["hold"]
    return result.call_args.args[2]["points"][0], point


@pytest.mark.parametrize("center,median", [
    (2.20409584, 0.50570464),  # Recorded hang-mugs call28: background and rack.
    (0.58352649, 0.52400929),  # Recorded call8: cup-edge depth difference.
])
def test_disagreeing_center_does_not_silently_become_a_precise_point(monkeypatch, center, median):
    depth = np.full((7, 7), median)
    depth[3, 3] = center
    entry, point = measured(monkeypatch, depth)
    assert entry["depth_m"] == round(median, 4)
    assert point.call_args.args[3] == median
    assert entry["center_depth_m"] == round(center, 4)
    assert entry["depth_range_m"] == [round(min(center, median), 4), round(max(center, median), 4)]
    assert entry["radius_px"] == 3
    assert "different surfaces" in entry["warning"]
    assert "radius_px=0" in entry["warning"]
    printed = compact({"tool": "measure_points", "ok": True, "points": [entry]})
    assert printed["points"][0]["warning"] == entry["warning"]


def test_single_pixel_query_uses_center_without_window_warning(monkeypatch):
    depth = np.full((7, 7), 3.5)
    depth[3, 3] = 0.5351
    entry, _ = measured(monkeypatch, depth, radius=0)
    assert entry["depth_m"] == entry["center_depth_m"] == 0.5351
    assert entry["depth_range_m"] == [0.5351, 0.5351]
    assert entry["radius_px"] == 0
    assert "warning" not in entry
    printed = compact({"tool": "measure_points", "points": [entry]})["points"][0]
    for key in ("depth_m", "center_depth_m", "depth_range_m", "radius_px"):
        assert printed[key] == entry[key]


def test_printed_measurement_keeps_diagnostics_without_center_disagreement(monkeypatch):
    # Xylophone retry call4: the clicked center and median agree on the table,
    # while nearby pixels include another surface. No warning is generated.
    depth = np.full((7, 7), 0.6678)
    depth[0, 0], depth[0, 1] = 0.6398, 0.6721
    entry, _ = measured(monkeypatch, depth)
    assert "warning" not in entry
    printed = compact({"tool": "measure_points", "points": [entry]})["points"][0]
    for key in ("uv", "world_m", "depth_m", "radius_px", "center_depth_m", "depth_range_m"):
        assert printed[key] == entry[key]


def test_uniform_patch_keeps_existing_background_warning(monkeypatch):
    entry, _ = measured(monkeypatch, np.ones((7, 7)), world=(0, 2.0, 0.05))
    assert entry["center_depth_m"] == 1.0
    assert "far from the table" in entry["warning"]
    assert "different surfaces" not in entry["warning"]


def test_invalid_center_is_explicit_even_when_neighborhood_is_valid(monkeypatch):
    depth = np.ones((7, 7))
    depth[3, 3] = np.nan
    entry, _ = measured(monkeypatch, depth)
    assert entry["depth_m"] == 1.0
    assert entry["center_depth_m"] is None
    assert "center pixel has no valid depth" in entry["warning"]
    printed = compact({"tool": "measure_points", "points": [entry]})["points"][0]
    assert printed["center_depth_m"] is None
    assert printed["depth_m"] == 1.0


def test_ambiguous_patch_preserves_background_warning_too(monkeypatch):
    depth = np.ones((7, 7))
    depth[3, 3] = 0.5
    entry, _ = measured(monkeypatch, depth, world=(0, 2.0, 0.05))
    assert "different surfaces" in entry["warning"]
    assert "far from the table" in entry["warning"]
