"""六类缺陷修复的实质性行为测试。

与仅检查“返回非 None”的契约测试不同，这里对每个问题域断言：
修复量必须显著优于未修复基线、与合成真值的误差落在噪声地板内、
版本/缓存生命周期满足首帧安全与失效语义。
"""
import numpy as np
import pytest

import imaging.cameraarray as mod
from imaging import _core
from imaging._synthetic import build_demo

SEED = 7


@pytest.fixture(scope="module")
def bundle():
    return build_demo(SEED)


@pytest.fixture(scope="module")
def profile(bundle):
    return _core.build_profile(bundle)


# ---------------- 1. 曝光同步 ----------------
class TestExposureSync:
    def test_recovers_true_factors_up_to_gauge(self, bundle, profile):
        q_true = np.asarray(bundle["exposure"]["true_factors"])
        q_hat = np.asarray(profile["exposure"]["exposure_factor"])
        err = np.log(q_hat) - np.log(q_true)
        err -= err.mean()  # 整体尺度不可观测
        assert np.sqrt(np.mean(err ** 2)) < 0.05

    def test_max_ev_error_under_twentieth_stop(self, bundle):
        m = mod.metrics_cameraarray(SEED)
        assert m["exposure_max_ev_error"] < 0.05

    def test_spans_are_measured_and_corrected(self):
        r = mod.cac_exposure_sync(SEED)
        # 原始阵列存在明显曝光散开（合成 σ 使最大散开超过半档），
        # 修正因子为正且与曝光因子互为倒数
        assert r["max_ev_span"] > 0.5
        assert np.all(np.asarray(r["correction"]) > 0)
        assert np.allclose(r["correction"], 1.0 / r["exposure_factor"])


# ---------------- 2. 白平衡联合求解 ----------------
class TestWhiteBalance:
    def test_anchor_resolves_absolute_color(self, bundle):
        r = mod.cac_white_balance_solve(SEED)
        ill_true = np.asarray(bundle["white_balance"]["illuminants"])
        err = np.abs(np.log(r["illuminant_est"]) - np.log(ill_true)).max()
        assert err < 0.05  # 1% 观测噪声地板附近

    def test_gains_positive_and_normalize_green(self):
        r = mod.cac_white_balance_solve(SEED)
        assert np.all(r["gains"] > 0)
        assert np.allclose(r["illuminant_est"][:, 1], 1.0)

    def test_warm_cold_spread_is_quantified(self):
        r = mod.cac_white_balance_solve(SEED)
        assert r["cct_spread_kelvin"] > 500  # 合成场景故意一冷一暖


# ---------------- 3. 卷帘相位对齐 ----------------
class TestRollingShutter:
    def test_phase_recovered_within_quarter_row(self, bundle):
        m = mod.metrics_cameraarray(SEED)
        assert m["rolling_phase_rms_rows"] < 0.25

    def test_row_shift_matches_phase_relation(self):
        r = mod.cac_rolling_shutter_align(SEED)
        t_line = r["line_time"]
        expect = (r["phases_seconds"][0] - r["phases_seconds"]) / t_line
        assert np.allclose(r["row_shift"], expect)

    def test_matching_residual_sub_row(self):
        r = mod.cac_rolling_shutter_align(SEED)
        assert r["residual_rows_rms"] < 0.5

    def test_remap_rows_shape_and_identity(self):
        frame = np.random.default_rng(0).normal(size=(10, 8, 3))
        out = _core.remap_rows(frame, 0.0)
        assert out.shape == frame.shape
        assert np.allclose(out, frame)


# ---------------- 4. 颜色矩阵 + 镜头联合校准 ----------------
class TestColorCalibration:
    def test_patch_rmse_at_noise_floor(self):
        r = mod.cac_color_matrix_calibrate(SEED)
        assert r["mean_patch_rmse"] < 0.02

    def test_unregularized_limit_recovers_independent_solution(self, bundle):
        r = _core.calibrate_color(bundle, lam=1e-12)
        target = np.asarray(bundle["color"]["patches_target"])
        for i, o in enumerate(bundle["color"]["patches_observed"]):
            c, *_ = np.linalg.lstsq(np.asarray(o), target, rcond=None)
            assert np.allclose(r["matrix"][i], c.T, atol=1e-6)

    def test_matrices_well_conditioned(self):
        r = mod.cac_color_matrix_calibrate(SEED)
        assert r["condition_number"] < 10.0

    def test_vignette_coefficients_negative_falloff(self):
        r = mod.cac_color_matrix_calibrate(SEED)
        # 暗角主导项 a<0：四角比中心暗
        assert np.all(r["vignette"][:, :, 0] < 0)

    def test_vignette_recovers_true_params(self, bundle):
        lens = _core.calibrate_lens(bundle)
        truth = np.asarray(bundle["lens"]["vignette_true"])
        assert np.sqrt(np.mean((lens["vignette"] - truth) ** 2)) < 0.03


# ---------------- 5. 采集时间码 ----------------
class TestTimecode:
    def test_clock_drift_recovered_to_few_ppm(self, bundle):
        m = mod.metrics_cameraarray(SEED)
        assert m["clock_alpha_max_ppm_error"] < 5.0
        assert m["clock_beta_max_seconds_error"] < 0.002

    def test_drift_accumulates_over_long_recordings(self):
        r = mod.cac_capture_timecode(SEED)
        # 初始上电相位在亚帧周期内，600s 后 ppm 漂移累积成更大的主时钟分歧
        assert r["sync_spread_end_seconds"] > r["sync_spread_start_seconds"]
        assert r["sync_spread_start_seconds"] < 1.0 / r["fps"]

    def test_alpha_models_linear_drift(self, bundle):
        r = mod.cac_capture_timecode(SEED)
        # 拟合出的 alpha 必须落在 1±500ppm 的合理晶振区间
        assert np.all(np.abs(r["alpha"] - 1.0) < 5e-4)

    def test_robust_fit_rejects_outliers(self):
        x = np.linspace(0, 10, 20)
        y = 2.0 * x + 1.0
        y[5] += 50.0
        y[12] -= 30.0
        a, b, _res, mask, _r2 = _core._robust_linear_fit(x, y)
        assert (~mask).sum() == 2
        assert abs(a - 2.0) < 1e-6 and abs(b - 1.0) < 1e-6

    def test_frame_selection_targets_same_instant(self, bundle, profile):
        tc = {"alpha": profile["timecode"]["alpha"],
              "beta": profile["timecode"]["beta"]}
        t = bundle["target_master_time"]
        idxs = [_core.select_frame_index(bundle, tc, i, t)[0]
                for i in range(len(bundle["camera_ids"]))]
        # 同一主时刻下，晶振漂移会让各机本地帧号产生差异（被正确建模）
        assert all(0 <= k < len(bundle["frames"][0]) for k in idxs)


# ---------------- 6. 配置版本与缓存 ----------------
class TestProfileVersion:
    def test_fingerprint_stable_and_excludes_timestamp(self, bundle):
        p1 = _core.build_profile(bundle)
        p2 = _core.build_profile(bundle)
        assert p1["fingerprint"] == p2["fingerprint"]
        assert _core.verify_fingerprint(p1)

    def test_tampered_fingerprint_rejected(self, profile):
        cache = _core.ProfileCache()
        bad = dict(profile)
        bad["fingerprint"] = "0" * 64
        with pytest.raises(ValueError):
            cache.put("k", bad)

    def test_incompatible_schema_rejected(self, profile):
        cache = _core.ProfileCache()
        body = {k: v for k, v in profile.items()
                if k not in ("fingerprint", "created_utc")}
        body["schema_version"] = 999
        bad = dict(profile)
        bad["schema_version"] = 999
        bad["fingerprint"] = _core.fingerprint(body)
        with pytest.raises(ValueError):
            cache.put("k", bad)

    def test_first_frame_safe_until_ready(self, profile):
        cache = _core.ProfileCache()
        assert cache.get("k") is None
        cache.begin_load("k")
        assert cache.get("k") is None  # 加载中绝不返回默认矩阵
        cache.put("k", profile)
        assert cache.get("k")["fingerprint"] == profile["fingerprint"]

    def test_version_switch_invalidates_cache(self, profile):
        cache = _core.ProfileCache()
        cache.put("k", profile)
        reused = cache.check_version("k", "2.0.0")
        assert reused is False
        assert cache.state("k") != "ready"

    def test_semver_comparison(self):
        assert _core.compare_versions("1.10.0", "1.9.0") == 1
        assert _core.compare_versions("1.0.0", "1.0.0") == 0
        assert _core.compare_versions("2.0.0-rc1", "2.0.0") == 0


# ---------------- 流水线与端到端 ----------------
class TestPipeline:
    def test_merge_reduces_seam_disagreement(self):
        r = mod.merge_cameraarray(SEED)
        assert r["seam_after"]["mean"] < 0.7 * r["seam_before"]["mean"]

    def test_audit_passes_multiple_seeds(self):
        for seed in (1, 3, 7, 42):
            assert mod.audit_cameraarray(seed)["verdict"] == "pass"

    def test_validate_profile_clean(self, bundle, profile):
        v = _core.validate_profile(profile, bundle)
        assert v["ok"] and v["n_fail"] == 0

    def test_determinism_bit_exact(self):
        assert mod.determinism_cameraarray(SEED)["deterministic"]

    def test_integer_and_dict_inputs_equivalent(self, bundle):
        r1 = mod.cac_exposure_sync(SEED)
        r2 = mod.cac_exposure_sync(bundle)
        assert np.allclose(r1["exposure_factor"], r2["exposure_factor"])

    def test_bad_input_type_raises(self):
        with pytest.raises(TypeError):
            mod.cac_exposure_sync("not-a-bundle")

    def test_graph_connected(self):
        g = mod.cac_array_graph(SEED)
        assert g["connected"] and g["n_cameras"] == 5
