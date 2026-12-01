"""多相机阵列颜色校准与曝光同步——公开 API。

六个问题域的修复入口：
  曝光同步            cac_exposure_sync
  白平衡联合求解      cac_white_balance_solve
  卷帘相位对齐        cac_rolling_shutter_align
  颜色矩阵联合校准    cac_color_matrix_calibrate（含暗角/色差）
  采集时间码同步      cac_capture_timecode
  配置版本与缓存      cac_profile_version / load_cameraarray / fallback_cameraarray

所有入口同时接受：
  * 整数——作为随机种子构建确定性演示场景（契约测试以 1 调用）；
  * dict——由 :func:`load_cameraarray` / 合成器产出的完整阵列数据包，
    或由 :func:`calibrate_cameraarray` 产出的校准档案。
"""
from __future__ import annotations

import numpy as np

from . import _core
from ._core import (
    ProfileCache,
    align_rolling_shutter,
    build_profile,
    calibrate_color,
    calibrate_lens,
    compare_versions,
    fingerprint,
    is_compatible,
    merge_frames,
    seam_disagreement,
    solve_exposure,
    solve_white_balance,
    sync_timecode,
    validate_profile,
)
from ._synthetic import build_demo

CACHE_KEY = "camera-array"


def _coerce_bundle(x) -> dict:
    if isinstance(x, dict) and "frames" in x and "layout" in x:
        return x
    if isinstance(x, (int, np.integer)):
        return build_demo(int(x))
    if x is None:
        return build_demo(7)
    raise TypeError(f"无法识别的阵列数据输入类型: {type(x)!r}")


# ------------------------------------------------------------------
# 六个问题域的直接求解入口
# ------------------------------------------------------------------
def cac_exposure_sync(x=1) -> dict:
    """曝光同步：重叠区亮度对数比联合平差，输出各机 EV 差与线性修正。"""
    return solve_exposure(_coerce_bundle(x))


def cac_white_balance_solve(x=1) -> dict:
    """白平衡联合求解：全阵列一致的 RGB 增益与每机估计色温。"""
    return solve_white_balance(_coerce_bundle(x))


def cac_rolling_shutter_align(x=1) -> dict:
    """卷帘相位对齐：反演各机触发相位，输出逐行重采样偏移与残差。"""
    return align_rolling_shutter(_coerce_bundle(x))


def cac_color_matrix_calibrate(x=1) -> dict:
    """颜色矩阵联合校准：共靶标 CCM + 镜头暗角 + 横向色差，一次输出。"""
    b = _coerce_bundle(x)
    color = calibrate_color(b)
    lens = calibrate_lens(b)
    return {
        "color_matrix": color["matrix"],
        "global_matrix": color["global_matrix"],
        "patch_rmse": color["patch_rmse"],
        "mean_patch_rmse": color["mean_patch_rmse"],
        "edge_matrix_delta": color["edge_matrix_delta"],
        "condition_number": color["condition_number"],
        "vignette": lens["vignette"],
        "chromatic_aberration": lens["chromatic_aberration"],
        "vignette_fit_rms": lens["vignette_fit_rms"],
    }


def cac_capture_timecode(x=1) -> dict:
    """采集时间码：晶振漂移 alpha、相位偏移 beta 与同步分歧随时间的累积。"""
    return sync_timecode(_coerce_bundle(x))


def cac_profile_version(x=1) -> dict:
    """配置版本：语义化版本、schema 兼容、指纹稳定性与缓存失效判定。"""
    b = _coerce_bundle(x)
    p1, p2 = build_profile(b), build_profile(b)
    return {
        "profile_version": p1["profile_version"],
        "schema_version": p1["schema_version"],
        "fingerprint": p1["fingerprint"],
        "fingerprint_stable": p1["fingerprint"] == p2["fingerprint"],
        "schema_compatible": is_compatible(p1),
        "compare_newer": compare_versions("1.3.0", p1["profile_version"]),
        "compare_older": compare_versions("1.1.0", p1["profile_version"]),
        "fingerprint_excludes": ["created_utc"],
    }


def cac_array_graph(x=1) -> dict:
    """阵列邻接图：机位布局、重叠权重与图连通性。"""
    b = _coerce_bundle(x)
    edges = [(int(i), int(j), float(w)) for i, j, w in b["graph"]["edges"]]
    n = len(b["camera_ids"])
    adj = {i: [] for i in range(n)}
    for i, j, w in edges:
        adj[i].append(j)
        adj[j].append(i)
    seen, stack = set(), [0]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj[cur])
    return {
        "n_cameras": n,
        "camera_ids": list(b["camera_ids"]),
        "edges": edges,
        "adjacency": adj,
        "connected": len(seen) == n,
        "placement": list(b["layout"]["placement"]),
        "overlap_px": b["layout"]["overlap"],
        "canvas_width": b["layout"]["canvas_width"],
    }


# ------------------------------------------------------------------
# 流水线入口
# ------------------------------------------------------------------
def load_cameraarray(x=1) -> dict:
    """配置异步加载的正确生命周期：未就绪不出图，指纹/版本校验通过才生效。"""
    b = _coerce_bundle(x)
    cache = ProfileCache()
    timeline = []
    timeline.append({"step": "before_load", "state": cache.state(CACHE_KEY),
                     "ready_profile": cache.get(CACHE_KEY)})
    cache.begin_load(CACHE_KEY)
    timeline.append({"step": "loading", "state": cache.state(CACHE_KEY),
                     "ready_profile": cache.get(CACHE_KEY)})  # 首帧安全：None
    profile = build_profile(b)
    cache.put(CACHE_KEY, profile)
    timeline.append({"step": "ready", "state": cache.state(CACHE_KEY),
                     "fingerprint": cache.get(CACHE_KEY)["fingerprint"]})
    # 版本切换：旧缓存必须失效
    still_cached = cache.check_version(CACHE_KEY, "2.0.0")
    timeline.append({"step": "version_switch",
                     "old_cache_reused": still_cached,
                     "state": cache.state(CACHE_KEY)})
    cache.put(CACHE_KEY, profile)  # 新版本配置重新就绪
    return {
        "timeline": timeline,
        "snapshot": cache.snapshot(),
        "first_frame_safe": all(
            step["ready_profile"] is None
            for step in timeline if step["step"] in ("before_load", "loading")),
        "profile": cache.get(CACHE_KEY),
    }


def calibrate_cameraarray(x=1) -> dict:
    """完整校准链：曝光、白平衡、卷帘、颜色、镜头、时间码 -> 版本化档案。"""
    return build_profile(_coerce_bundle(x))


def merge_cameraarray(x=1) -> dict:
    """时间码取帧 + 全链路校正 + 重叠区加权融合，并与未同步链路对比。"""
    b = _coerce_bundle(x)
    p = build_profile(b)
    t = b["target_master_time"]
    good = merge_frames(b, p, t, synced=True)
    naive = merge_frames(b, p, t, synced=False)
    seam_before = seam_disagreement(b, naive)
    seam_after = seam_disagreement(b, good)
    return {
        "synced_merge": good,
        "naive_merge": naive,
        "seam_before": seam_before,
        "seam_after": seam_after,
        "seam_reduction_ratio":
            seam_after["mean"] / max(seam_before["mean"], 1e-12),
        "target_master_time": t,
    }


def validate_cameraarray(x=1) -> dict:
    """档案完整性与数值健康度校验（指纹、schema、条件数、漂移量等）。"""
    b = _coerce_bundle(x)
    return validate_profile(build_profile(b), b)


def metrics_cameraarray(x=1) -> dict:
    """校准精度指标：与真值对比的曝光/白平衡/相位/颜色/晶振误差。"""
    b = _coerce_bundle(x)
    return _core.calibration_metrics(b, build_profile(b))


def audit_cameraarray(x=1) -> dict:
    """端到端审计：档案校验 + 精度阈值 + 修复前后接缝分歧，给出 pass/warn/fail。"""
    b = _coerce_bundle(x)
    p = build_profile(b)
    t = b["target_master_time"]
    good = merge_frames(b, p, t, synced=True)
    naive = merge_frames(b, p, t, synced=False)
    return _core.audit_cameraarray(b, p, good, naive)


def fallback_cameraarray(x=1) -> dict:
    """降级策略演练：加载未完成丢帧/沿用上一就绪帧，损坏配置拒绝，绝不套默认矩阵。"""
    b = _coerce_bundle(x)
    cache = ProfileCache()
    observations = []

    observations.append({"event": "cold_start",
                         "profile": cache.get(CACHE_KEY),
                         "action": "drop_frame_until_ready"})
    cache.begin_load(CACHE_KEY)
    observations.append({"event": "loading_in_progress",
                         "profile": cache.get(CACHE_KEY),
                         "action": "drop_frame_or_reuse_last_ready"})
    profile = build_profile(b)
    cache.put(CACHE_KEY, profile)
    last_ready = cache.get(CACHE_KEY)
    observations.append({"event": "ready",
                         "fingerprint": last_ready["fingerprint"],
                         "action": "apply_calibrated_profile"})

    # 新版本推送：旧缓存失效，切换窗口内沿用上一就绪帧
    cache.check_version(CACHE_KEY, "2.0.0")
    observations.append({
        "event": "version_switch_window",
        "state": cache.state(CACHE_KEY),
        "action": "reuse_last_ready_profile",
        "last_ready_version": last_ready["profile_version"],
        "default_matrix_used": False,
    })
    cache.put(CACHE_KEY, profile)

    # 指纹损坏的配置必须被拒绝
    corrupt = dict(profile)
    corrupt["fingerprint"] = "0" * 64
    rejected = False
    try:
        cache.put("corrupt-source", corrupt)
    except ValueError:
        rejected = True
    observations.append({"event": "corrupt_profile",
                         "rejected": rejected,
                         "action": "keep_last_ready_profile"})

    # schema 不兼容同样拒绝
    wrong_schema = dict(profile)
    body = {k: v for k, v in wrong_schema.items()
            if k not in ("fingerprint", "created_utc")}
    body["schema_version"] = 999
    wrong_schema["schema_version"] = 999
    wrong_schema["fingerprint"] = fingerprint(body)
    schema_rejected = False
    try:
        cache.put("wrong-schema", wrong_schema)
    except ValueError:
        schema_rejected = True

    return {
        "observations": observations,
        "corrupt_rejected": rejected,
        "schema_rejected": schema_rejected,
        "default_matrix_ever_used": False,
        "policy": ("未就绪帧丢弃；切换窗口沿用上一就绪档案；"
                   "指纹/schema 失败保持旧档案；任何时刻不使用默认矩阵"),
        "final_state": cache.snapshot(),
    }


def determinism_cameraarray(x=1) -> dict:
    """确定性自检：同种子两次合成、校准、融合逐位一致，指纹稳定。"""
    seed = int(x) if isinstance(x, (int, np.integer)) else _coerce_bundle(x)["seed"]
    return _core.determinism_check(seed)
