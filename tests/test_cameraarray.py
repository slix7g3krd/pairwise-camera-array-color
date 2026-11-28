import pytest
import imaging.cameraarray as mod

CASES = [
    ("cac_exposure_sync", (1,)),
    ("cac_white_balance_solve", (1,)),
    ("cac_rolling_shutter_align", (1,)),
    ("cac_color_matrix_calibrate", (1,)),
    ("cac_capture_timecode", (1,)),
    ("cac_profile_version", (1,)),
    ("cac_array_graph", (1,)),
    ("load_cameraarray", (1,)),
    ("calibrate_cameraarray", (1,)),
    ("merge_cameraarray", (1,)),
    ("validate_cameraarray", (1,)),
    ("metrics_cameraarray", (1,)),
    ("audit_cameraarray", (1,)),
    ("fallback_cameraarray", (1,)),
    ("determinism_cameraarray", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
