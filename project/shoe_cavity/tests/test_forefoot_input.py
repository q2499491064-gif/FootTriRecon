import json

import numpy as np
import pytest

from shoe_cavity.contract import ContractError
from shoe_cavity.foot_measure import FootFrame
from shoe_cavity.forefoot_input import FILE_NAME, ForefootBlocked, load_forefoot_input

FL = 250.0


def canonical_outline(step=1.0):
    """Half-ellipse round the toes, medial (y < 0 in the left-foot frame) → toe → lateral, from u = 0.55 on, a point every ``step`` mm of arc."""
    a, b = 0.45 * FL, 45.0
    phi = np.linspace(-np.pi / 2, np.pi / 2, 4000)
    P = np.c_[0.55 * FL + a * np.cos(phi), b * np.sin(phi)]
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0.0, d[-1], step)
    return np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]


def make_frame(mirrored=False):
    ang = np.deg2rad(25.0)
    R = np.array([[np.cos(ang), np.sin(ang), 0.0], [-np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    return FootFrame(R=R, origin=np.array([120.0, -40.0, 0.0]), mirrored=mirrored)


def make_file(frame=None, footedness="left", z_ref=15.0, flags=(), **over):
    C = canonical_outline()
    if frame is not None:
        W = frame.invert(np.c_[C, np.full(len(C), z_ref)])[:, :2]
        o3 = frame.invert(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        axis = {"origin": list(o3[0]), "direction": list(o3[1] - o3[0]), "FL_b4": FL}
    else:
        W, axis = C, {"origin": [0.0, 0.0, 0.0], "direction": [1.0, 0.0, 0.0], "FL_b4": FL}
    m = {
        "contract_version": "foot-input-v1.2", "forefoot_spec_version": "ff-v0.1", "frame": "world" if frame is not None else "canonical", "footedness": footedness,
        "axis_b4": axis, "camera_top": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "image_size": [10, 10]},
        "HV": {"value": 9.8, "std": 2.4, "std_repeat": 1.0, "def_id": "ff-v0.1:HVa", "flags": []},
        "HV_m": {"value": 7.1, "std": 2.6, "std_repeat": 1.1, "def_id": "ff-v0.1:HVm", "flags": []},
        "V5": {"value": 4.1, "std": 2.4, "std_repeat": 1.0, "def_id": "ff-v0.1:QVa", "flags": []},
        "toe_type": {"class": "egyptian", "p": {"egyptian": 0.7, "greek": 0.2, "square": 0.1}, "d12": {"value": 3.2, "std": 1.0, "std_repeat": 0.6, "def_id": "ff-v0.1:D12"}},
        "outline": {"z_ref": z_ref, "points_world": W.tolist(), "segments": {"unvalidated": [[0, 120]]}, "std": {"medial": 0.6, "toe": 0.9, "lateral": 0.6}},
        "qc": {"flags": list(flags), "n_views": 1},
    }
    m.update(over)
    return m


@pytest.mark.parametrize("mirrored", [False, True])
def test_world_outline_is_brought_to_the_canonical_frame_with_the_meshs_frame(mirrored):
    fr = make_frame(mirrored)
    fi = load_forefoot_input(make_file(fr, "right" if mirrored else "left"), fr, FL, "right" if mirrored else "left")
    C = canonical_outline()
    assert np.allclose(fi.outline_xy, C, atol=1e-9)
    assert fi.use_outline and all(fi.use(k) for k in ("HV", "HV_m", "V5", "d12"))
    assert fi.outline_xy[0, 1] < fi.outline_xy[-1, 1]  # medial first
    # the B4 axis follows the same transform: it is the canonical x axis here (the frame was built on it)
    assert np.allclose(fi.axis_b4["direction"], [1.0, 0.0, 0.0], atol=1e-9) and np.allclose(fi.axis_b4["origin"], 0.0, atol=1e-9)
    assert fi.camera_top["image_size"] == [10, 10]  # the camera stays in the world frame


def test_sigma_follows_the_parts_and_unvalidated_segments_get_weight_zero():
    fr = make_frame()
    fi = load_forefoot_input(make_file(fr), fr, FL, "left")
    u = fi.outline_xy[:, 0] / FL
    toe = u >= 0.85
    assert np.all(fi.outline_sigma[toe] == 0.9)
    first, last = np.flatnonzero(toe)[[0, -1]]
    assert np.all(fi.outline_sigma[:first] == 0.6) and np.all(fi.outline_sigma[last + 1 :] == 0.6)
    assert np.all(fi.outline_weight[:121] == 0.0) and np.all(fi.outline_weight[121:] == 1.0)


def test_unvalidated_flag_without_ranges_uses_the_055_070_part():
    fr = make_frame()
    m = make_file(fr, flags=["outline_unvalidated_segment"])
    m["outline"]["segments"] = {}
    fi = load_forefoot_input(m, fr, FL, "left")
    u = fi.outline_xy[:, 0] / FL
    assert np.all(fi.outline_weight[(u >= 0.55) & (u <= 0.70)] == 0.0) and fi.outline_weight[np.argmax(u)] == 1.0


def test_missing_file_is_none_and_a_directory_is_read(tmp_path):
    assert load_forefoot_input(tmp_path, None, FL) is None
    (tmp_path / FILE_NAME).write_text(json.dumps(make_file()), encoding="utf-8")
    fi = load_forefoot_input(tmp_path, None, FL, "left")
    assert fi.frame_source == "canonical" and fi.use_outline


def test_world_file_needs_the_mesh_frame_and_the_footedness_must_agree():
    fr = make_frame()
    with pytest.raises(ContractError, match="no world"):
        load_forefoot_input(make_file(fr), None, FL, "left")
    with pytest.raises(ContractError, match="differs"):
        load_forefoot_input(make_file(fr, "left"), fr, FL, "right")
    with pytest.raises(ContractError, match="does not match"):
        load_forefoot_input(make_file(fr, "right"), fr, FL, "right")  # a right-foot file with the frame of a left foot


def test_reversed_outline_is_refused():
    fr = make_frame()
    m = make_file(fr)
    m["outline"]["points_world"] = m["outline"]["points_world"][::-1]
    with pytest.raises(ContractError, match="medial"):
        load_forefoot_input(m, fr, FL, "left")


def test_version_and_definition_checks():
    fr = make_frame()
    with pytest.raises(ContractError, match="foot-input-v1.2"):
        load_forefoot_input(make_file(fr, contract_version="foot-input-v1.1"), fr, FL, "left")
    with pytest.raises(ContractError, match="forefoot_spec_version"):
        load_forefoot_input(make_file(fr, forefoot_spec_version="ff-v0.2"), fr, FL, "left")
    m = make_file(fr)
    m["HV"]["def_id"] = "other:HV"
    fi = load_forefoot_input(m, fr, FL, "left")
    assert not fi.use("HV") and fi.use("V5") and any("def_id" in w for w in fi.warnings)


def test_dev_not_met_item_is_reported_but_not_used():
    fr = make_frame()
    fi = load_forefoot_input(make_file(fr, flags=["dev_not_met:HV"]), fr, FL, "left")
    assert not fi.use("HV") and fi.use("HV_m") and fi.use("V5") and fi.use("d12") and fi.use_outline
    fi = load_forefoot_input(make_file(fr, flags=["dev_not_met:outline"]), fr, FL, "left")
    assert not fi.use_outline and fi.use("HV")
    m = make_file(fr)
    m["V5"]["flags"] = ["dev_not_met"]
    assert not load_forefoot_input(m, fr, FL, "left").use("V5")


def test_flag_effects_on_the_development_path():
    fr = make_frame()
    cases = {"hv_no_notch": ("HV", "HV_m"), "qv_no_notch": ("V5",), "toe_peaks_missing": ("d12",)}
    for flag, gone in cases.items():
        fi = load_forefoot_input(make_file(fr, flags=[flag]), fr, FL, "left")
        for k in ("HV", "HV_m", "V5", "d12"):
            assert fi.use(k) == (k not in gone), (flag, k)
        assert fi.use_outline
    for flag in ("mask_clipped", "a2_refine_missing"):
        fi = load_forefoot_input(make_file(fr, flags=[flag]), fr, FL, "left")
        assert not fi.use_outline and fi.use("HV")
    fi = load_forefoot_input(make_file(fr, flags=["forefoot_outline_missing"]), fr, FL, "left")
    assert not fi.use_outline and not any(fi.use(k) for k in ("HV", "HV_m", "V5", "d12"))
    fi = load_forefoot_input(make_file(fr, flags=["something_new"]), fr, FL, "left")
    assert fi.use_outline and any("unknown" in w for w in fi.warnings)


def test_print_path_blocks():
    fr = make_frame()
    for flag in ("forefoot_outline_missing", "mask_clipped", "scan_toes_merged", "something_new"):
        with pytest.raises(ForefootBlocked):
            load_forefoot_input(make_file(fr, flags=[flag]), fr, FL, "left", mode="print")
    fi = load_forefoot_input(make_file(fr, flags=["mask_clipped"]), fr, FL, "left", mode="print", on_block="return")
    assert fi.blocked and not fi.use_outline and not fi.use("HV")
    # a canonical-frame file is for synthetic feet only
    with pytest.raises(ForefootBlocked):
        load_forefoot_input(make_file(), None, FL, "left", mode="print")
    ok = load_forefoot_input(make_file(fr, flags=["hv_no_notch"]), fr, FL, "left", mode="print")
    assert ok.use_outline and not ok.use("HV")


def test_non_finite_and_missing_sigma_are_refused():
    fr = make_frame()
    m = make_file(fr)
    m["outline"]["std"] = {"medial": 0.6}
    with pytest.raises(ContractError, match="medial / toe / lateral"):
        load_forefoot_input(m, fr, FL, "left")
    m = make_file(fr)
    m["outline"]["points_world"][5] = [float("nan"), 0.0]
    with pytest.raises(ContractError, match="finite"):
        load_forefoot_input(m, fr, FL, "left")
    m = make_file(fr)
    m["V5"]["std"] = 0.0
    assert not load_forefoot_input(m, fr, FL, "left").use("V5")  # a zero σ is no information about how much to trust it
