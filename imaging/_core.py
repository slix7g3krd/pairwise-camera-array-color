"""多相机阵列校准与同步的核心算法（纯 numpy 实现）。

六个问题域与函数对应关系：
1. 曝光同步           -> solve_exposure      （重叠区亮度对数比 + 图拉普拉斯）
2. 白平衡联合求解     -> solve_white_balance （相邻机色比约束的全局最小二乘）
3. 卷帘相位对齐       -> align_rolling_shutter（行特征时序方程，相位联合平差）
4. 颜色矩阵联合校准   -> calibrate_color     （共靶标 + 相邻机正则的联合 CCM，
                         暗角/色差一并联合校正）
5. 采集时间码同步     -> sync_timecode       （晶振漂移线性模型 + 抗差拟合）
6. 配置版本与缓存     -> Profile / ProfileCache（指纹、版本比较、失效策略）
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

import numpy as np

SCHEMA_VERSION = 2
PROFILE_VERSION = "1.2.0"


# --------------------------------------------------------------------------
# 通用工具
# --------------------------------------------------------------------------
def _edges(graph):
    return [(int(i), int(j)) for i, j, _w in graph["edges"]]


def _laplacian_system(n, rows, rhs):
    """把成对差分约束 ``x_i - x_j = rhs`` 堆成最小二乘，再钉住 0 号节点。"""
    a = np.zeros((len(rows) + 1, n))
    b = np.zeros(len(rows) + 1)
    for k, (i, j) in enumerate(rows):
        a[k, i] = 1.0
        a[k, j] = -1.0
        b[k] = rhs[k]
    a[-1, 0] = 1.0  # gauge：x_0 = 0，之后再整体平移到零均值
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    return x


def mccamy_cct(u, v):
    """由 log(R/G)、log(B/G) 估计相关色温（McCamy 近似公式）。"""
    r, g, b = math.exp(u), 1.0, math.exp(v)
    s = r + g + b
    x, y = r / s, g / s
    denom = y - 0.1858
    if abs(denom) < 1e-6:
        return float("inf")
    n = (x - 0.3320) / denom
    return float(-449.0 * n ** 3 + 3525.0 * n ** 2 - 6823.8 * n + 5520.33)


def to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def canonical_json(payload) -> str:
    return json.dumps(to_jsonable(payload), sort_keys=True, separators=(",", ":"))


def fingerprint(payload) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# 1. 曝光同步
# --------------------------------------------------------------------------
def solve_exposure(bundle: dict) -> dict:
    """重叠区亮度比约束下求各机相对曝光因子。

    重叠像素满足 ``L_ij = S_ij * q_i``、``L_ji = S_ij * q_j``，
    故 ``log q_i - log q_j = log(L_ij / L_ji)``。在机位邻接图上
    联合最小二乘，避免逐对传递累积误差；解整体平移到几何均值为 1。
    """
    n = len(bundle["camera_ids"])
    luma = bundle["exposure"]["luma"]
    rows, rhs, weights = [], [], []
    for (i, j), (li, lj) in luma.items():
        rows.append((i, j))
        rhs.append(math.log(li) - math.log(lj))
        weights.append(min(li, lj) + 1e-6)  # 亮区信噪比高，权重大
    w = np.sqrt(np.asarray(weights))
    log_q = _laplacian_system(n, rows, np.asarray(rhs))
    # 加权平移到零均值（阵列平均曝光为参考平面）
    log_q = log_q - np.average(log_q, weights=np.ones(n))
    factors = np.exp(log_q)
    target = float(bundle["exposure"].get("target", 0.5))
    return {
        "log_exposure": log_q,
        "exposure_factor": factors,                    # 估计的各机曝光倍数
        "ev_offset": np.log2(factors),                # 档（stop）
        "correction": 1.0 / factors,                  # 融合时施加的线性修正
        "target": target,
        "max_ev_span": float(np.log2(factors.max() / factors.min())),
        "edge_count": len(rows),
    }


# --------------------------------------------------------------------------
# 2. 白平衡联合求解
# --------------------------------------------------------------------------
def solve_white_balance(bundle: dict) -> dict:
    """联合求解全阵列一致的白平衡增益。

    两类约束加权联合最小二乘：
      * 绝对锚点——各机对同一张中性灰卡的观测直接给出本机光源颜色，
        解决纯相邻图方程只能恢复机间相对差、绝对色温不可观测的 gauge 问题；
      * 相对边约束——相邻机重叠区颜色比 ``log I_i - log I_j = log ratio``，
        把阵列耦合到同一光源流形，抑制单机 AWB 抖动造成的接缝色阶。
    G 通道为基准（log=0），R、B 两通道各自独立求解。
    """
    n = len(bundle["camera_ids"])
    wb = bundle["white_balance"]
    ill = np.asarray(wb["illuminants"], dtype=np.float64)
    edges = _edges(bundle["graph"])
    log_ill = np.log(ill)
    neutral = np.asarray(wb["neutral_patch"], dtype=np.float64)
    log_neutral = np.log(neutral)
    edge_ratios = wb["edge_color_ratios"]
    w_anchor, w_edge = 2.0, 1.0   # 灰卡锚点权重高于单条边约束
    est = np.zeros_like(log_ill)
    for c in (0, 2):
        rows, rhs, weights = [], [], []
        for i in range(n):  # 绝对锚点：x_i = log(灰卡观测_c)
            rows.append((i, i))
            rhs.append(log_neutral[i, c])
            weights.append(w_anchor)
        for i, j in edges:  # 相对边：x_i - x_j = 重叠区对数比观测
            rows.append((i, j))
            rhs.append(float(np.asarray(edge_ratios[(i, j)])[c]))
            weights.append(w_edge)
        a = np.zeros((len(rows), n))
        b = np.zeros(len(rows))
        for k, (i, j) in enumerate(rows):
            wk = np.sqrt(weights[k])
            a[k, i] = wk
            if i != j:
                a[k, j] = -wk
            b[k] = rhs[k] * wk
        x, *_ = np.linalg.lstsq(a, b, rcond=None)
        est[:, c] = x
    est[:, 1] = 0.0
    illuminant_est = np.exp(est)
    gains = 1.0 / illuminant_est  # 白平衡增益：raw / 光源颜色
    cct = np.array([mccamy_cct(est[i, 0], est[i, 2]) for i in range(n)])
    return {
        "gains": gains,
        "illuminant_est": illuminant_est,
        "cct_kelvin": cct,
        "cct_spread_kelvin": float(np.nanmax(cct) - np.nanmin(cct)),
        "edges_used": len(edges),
        "anchor_used": n,
    }


# --------------------------------------------------------------------------
# 3. 卷帘相位对齐
# --------------------------------------------------------------------------
def align_rolling_shutter(bundle: dict) -> dict:
    """由相邻机匹配行特征反演各机触发相位，并给出逐行重采样偏移。

    同一世界特征在两机中满足
    ``phase_i + r_i * t_line = phase_j + r_j * t_line``，
    全部特征行组成关于相位的线性方程组，一次最小二乘联合平差。
    """
    n = len(bundle["camera_ids"])
    t_line = float(bundle["shutter"]["line_time"])
    feats = bundle["shutter"]["features"]
    a_rows, b_vals, pair_meta = [], [], []
    for (i, j), pts in feats.items():
        pts = np.asarray(pts)
        for r_i, r_j in pts:
            a_rows.append((i, j))
            b_vals.append((r_j - r_i) * t_line)
    a = np.zeros((len(a_rows), n))
    for k, (i, j) in enumerate(a_rows):
        a[k, i] = 1.0
        a[k, j] = -1.0
    gauge = np.zeros((1, n))
    gauge[0, 0] = 1.0
    a = np.vstack([a, gauge])
    b = np.concatenate([np.asarray(b_vals), [0.0]])
    phases, *_ = np.linalg.lstsq(a, b, rcond=None)
    phases = phases - phases.mean()  # 绝对相位不可观测，取阵列均值为零
    # 以 0 号机时间线为参考：目标行 r 在本机应采样的源行 = r + row_shift
    row_shift = (phases[0] - phases) / t_line
    residuals = []
    for (i, j), pts in feats.items():
        pts = np.asarray(pts)
        pred = (phases[j] - phases[i]) / t_line + pts[:, 1]
        residuals.append(pred - pts[:, 0])
    res = np.concatenate(residuals)
    return {
        "phases_seconds": phases,
        "line_time": t_line,
        "row_shift": row_shift,                 # 融合重采样时的源行偏移
        "residual_rows_rms": float(np.sqrt(np.mean(res ** 2))),
        "max_abs_phase_seconds": float(np.max(np.abs(phases))),
    }


def remap_rows(frame: np.ndarray, shift: float) -> np.ndarray:
    """按浮点行偏移做线性插值重采样（卷帘对齐用）。"""
    h = frame.shape[0]
    src = np.clip(np.arange(h, dtype=np.float64) + shift, 0.0, h - 1.0)
    r0 = np.floor(src).astype(int)
    r1 = np.clip(r0 + 1, 0, h - 1)
    frac = (src - r0)[:, None, None]
    return frame[r0] * (1.0 - frac) + frame[r1] * frac


# --------------------------------------------------------------------------
# 4. 颜色矩阵联合校准（含暗角、横向色差）
# --------------------------------------------------------------------------
def calibrate_color(bundle: dict, lam: float = 0.001) -> dict:
    """所有机位对同一标准色卡求解校正矩阵，相邻机之间加矩阵平滑正则。

    校正约定：``corrected = observed @ C.T``，目标是标准色卡真值。
    联合正则把阵列约束到一个共同的全局色响应流形上，消除单机独立
    求解造成的边缘偏色；暗角与色差在 :func:`calibrate_lens` 中联合校正。
    """
    n = len(bundle["camera_ids"])
    target = np.asarray(bundle["color"]["patches_target"], dtype=np.float64)
    observed = [np.asarray(o, dtype=np.float64)
                for o in bundle["color"]["patches_observed"]]
    edges = _edges(bundle["graph"])
    deg = np.zeros(n)
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1

    all_o = np.vstack(observed)
    all_p = np.vstack([target] * n)
    global_matrix, *_ = np.linalg.lstsq(all_o, all_p, rcond=None)
    global_matrix = global_matrix.T

    # 数据项按每机自强度归一化，使 lam 成为无量纲的相对正则权重，
    # 否则 OᵀO 量级决定一切，正则强度随靶标数量/亮度漂移而失控。
    data_scale = np.array([np.trace(o.T @ o) / 3.0 for o in observed])

    matrices = np.zeros((n, 3, 3))
    for c in range(3):  # 每个输出通道独立解 3n 维正规方程
        big = np.zeros((3 * n, 3 * n))
        rhs = np.zeros(3 * n)
        for i in range(n):
            o_i = observed[i]
            reg = lam * data_scale[i] * deg[i]
            big[3 * i:3 * i + 3, 3 * i:3 * i + 3] = \
                o_i.T @ o_i + reg * np.eye(3)
            rhs[3 * i:3 * i + 3] = o_i.T @ target[:, c]
        for i, j in edges:
            edge_reg = lam * 0.5 * (data_scale[i] + data_scale[j])
            for k in range(3):
                ii, jj = 3 * i + k, 3 * j + k
                big[ii, ii] += edge_reg
                big[jj, jj] += edge_reg
                big[ii, jj] -= edge_reg
                big[jj, ii] -= edge_reg
        x, *_ = np.linalg.lstsq(big, rhs, rcond=None)
        # 块方程 (OᵀO)w=Oᵀt_c 的解 w_c 是输出通道 c 的三个*输入*通道系数；
        # 矩阵约定为行=输出、列=输入，故 w_c 写入第 c 行。
        for i in range(n):
            matrices[i, c, :] = x[3 * i:3 * i + 3]

    residuals = np.zeros(n)
    for i in range(n):
        # M 行=输出、列=输入，故 corrected = observed @ M.T
        corrected = observed[i] @ matrices[i].T
        residuals[i] = float(np.sqrt(np.mean((corrected - target) ** 2)))
    edge_delta = np.mean([np.linalg.norm(matrices[i] - matrices[j])
                          for i, j in edges]) if edges else 0.0
    cond = float(np.max(np.linalg.cond(matrices)))
    return {
        "matrix": matrices,
        "global_matrix": global_matrix,
        "patch_rmse": residuals,
        "mean_patch_rmse": float(residuals.mean()),
        "edge_matrix_delta": float(edge_delta),
        "condition_number": cond,
        "lambda": lam,
    }


def calibrate_lens(bundle: dict) -> dict:
    """联合校正镜头暗角（径向 2/4 次项）与横向色差（径向线性偏移）。"""
    n = len(bundle["camera_ids"])
    h = int(bundle["shutter"]["height"])
    w = int(bundle["layout"]["width"])
    vignette = np.zeros((n, 3, 2))
    ca = np.zeros((n, 3))
    vign_rms = np.zeros((n, 3))
    for i in range(n):
        ff = bundle["lens"]["flatfield"][i]
        rho = np.asarray(ff["rho"])
        vals = np.asarray(ff["values"])
        basis = np.stack([rho ** 2, rho ** 4], axis=1)
        for c in range(3):
            coef, *_ = np.linalg.lstsq(basis, vals[:, c] - 1.0, rcond=None)
            vignette[i, c] = coef
            fit = 1.0 + basis @ coef
            vign_rms[i, c] = np.sqrt(np.mean((fit - vals[:, c]) ** 2))
        pts = bundle["lens"]["ca_points"][i]
        r_g = np.asarray(pts["r_green"])
        r_max = h / 2.0
        feature = r_g * (r_g / r_max) ** 2  # r_c - r_g = k * r_g * rho^2
        for c in range(3):
            r_c = np.asarray(pts["channels"][c])
            k, *_ = np.linalg.lstsq(feature[:, None], r_c - r_g, rcond=None)
            ca[i, c] = k[0]
    yy, xx = np.mgrid[0:h, 0:w]
    rho_mesh = np.sqrt(((xx - w / 2) / (w / 2)) ** 2
                       + ((yy - h / 2) / (h / 2)) ** 2)
    return {
        "vignette": vignette,
        "chromatic_aberration": ca,
        "grid": {"height": h, "width": w, "rho": rho_mesh},
        "vignette_fit_rms": vign_rms,
    }


def vignette_gain_map(vignette_i: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """返回暗角修正增益图（h x w x 3）。"""
    a = vignette_i[:, 0][None, None, :]
    b = vignette_i[:, 1][None, None, :]
    attenuation = 1.0 + a * rho[..., None] ** 2 + b * rho[..., None] ** 4
    return 1.0 / attenuation


# --------------------------------------------------------------------------
# 5. 采集时间码同步
# --------------------------------------------------------------------------
def _robust_linear_fit(x, y, passes=2, sigma=3.0):
    mask = np.ones_like(x, dtype=bool)
    coef = None
    for _ in range(passes + 1):
        a = np.stack([x[mask], np.ones(mask.sum())], axis=1)
        coef, *_ = np.linalg.lstsq(a, y[mask], rcond=None)
        resid = y - (coef[0] * x + coef[1])
        s = np.std(resid[mask]) + 1e-12
        new_mask = np.abs(resid) < sigma * s
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    resid = y - (coef[0] * x + coef[1])
    ss_res = float(np.sum(resid[mask] ** 2))
    ss_tot = float(np.sum((y[mask] - y[mask].mean()) ** 2)) + 1e-12
    return coef[0], coef[1], resid, mask, 1.0 - ss_res / ss_tot


def sync_timecode(bundle: dict) -> dict:
    """对每台相机拟合 ``t_master = alpha * t_local + beta``。

    alpha 表征本地晶振相对主时钟的漂移率，beta 是上电相位偏移；
    两轮 3σ 抗差拟合抑制丢脉冲/野点。融合时用该模型把目标主时间
    反算成各机本地取帧时间，杜绝取到不同瞬间造成的重影。
    """
    n = len(bundle["camera_ids"])
    alpha = np.zeros(n)
    beta = np.zeros(n)
    detail = []
    for i, pulses in enumerate(bundle["timecode"]["pulses"]):
        p = np.asarray(pulses)
        a, b, resid, mask, r2 = _robust_linear_fit(p[:, 0], p[:, 1])
        alpha[i], beta[i] = a, b
        detail.append({
            "camera": bundle["camera_ids"][i],
            "drift_ppm": (a - 1.0) * 1e6,
            "offset_seconds": b,
            "residual_rms_seconds": float(np.sqrt(np.mean(resid[mask] ** 2))),
            "outliers": int((~mask).sum()),
            "r_squared": float(r2),
        })
    # 漂移累积度量：同一本地时刻各机映射到的主时刻跨度。
    # t=0 时只剩上电相位（亚帧周期），随录制时长 ppm 漂移线性放大。
    t_span = 600.0
    spread = {}
    for t_local in (0.0, t_span):
        masters = alpha * t_local + beta
        spread[t_local] = float(masters.max() - masters.min())
    return {
        "alpha": alpha,
        "beta": beta,
        "per_camera": detail,
        "sync_spread_start_seconds": spread[0.0],
        "sync_spread_end_seconds": spread[t_span],
        "fps": float(bundle["timecode"]["fps"]),
    }


def select_frame_index(bundle, tc, cam_index, target_master_time):
    a, b = tc["alpha"][cam_index], tc["beta"][cam_index]
    t_local = (target_master_time - b) / a
    times = np.asarray(bundle["timecode"]["frame_local_times"][cam_index])
    idx = int(np.argmin(np.abs(times - t_local)))
    return idx, float(t_local)


# --------------------------------------------------------------------------
# 6. 校准档案、指纹与版本化缓存
# --------------------------------------------------------------------------
def build_profile(bundle: dict) -> dict:
    """跑完整校准链并封装成带指纹的版本化配置档案。"""
    expo = solve_exposure(bundle)
    wb = solve_white_balance(bundle)
    rolling = align_rolling_shutter(bundle)
    color = calibrate_color(bundle)
    lens = calibrate_lens(bundle)
    tc = sync_timecode(bundle)
    payload = {
        "profile_version": PROFILE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "camera_ids": list(bundle["camera_ids"]),
        "exposure": {
            "exposure_factor": expo["exposure_factor"],
            "correction": expo["correction"],
            "ev_offset": expo["ev_offset"],
            "target": expo["target"],
        },
        "white_balance": {"gains": wb["gains"],
                          "illuminant_est": wb["illuminant_est"]},
        "rolling": {"phases_seconds": rolling["phases_seconds"],
                    "row_shift": rolling["row_shift"],
                    "line_time": rolling["line_time"]},
        "color": {"matrix": color["matrix"],
                  "global_matrix": color["global_matrix"]},
        "lens": {"vignette": lens["vignette"],
                 "chromatic_aberration": lens["chromatic_aberration"],
                 "grid": {"height": lens["grid"]["height"],
                          "width": lens["grid"]["width"]}},
        "timecode": {"alpha": tc["alpha"], "beta": tc["beta"],
                     "fps": tc["fps"]},
    }
    profile = dict(payload)
    profile["fingerprint"] = fingerprint(payload)
    profile["created_utc"] = datetime.now(timezone.utc).isoformat()
    return profile


def verify_fingerprint(profile: dict) -> bool:
    body = {k: v for k, v in profile.items()
            if k not in ("fingerprint", "created_utc")}
    return fingerprint(body) == profile.get("fingerprint")


def compare_versions(a: str, b: str) -> int:
    """语义化版本比较：a>b 返回 1，相等 0，a<b -1。"""
    def parts(v):
        core = v.split("+", 1)[0].split("-", 1)[0]
        return tuple(int(x) for x in core.split("."))
    pa, pb = parts(a), parts(b)
    return (pa > pb) - (pa < pb)


def is_compatible(profile: dict, schema_version: int = SCHEMA_VERSION) -> bool:
    return int(profile.get("schema_version", -1)) == schema_version


class ProfileCache:
    """配置缓存：加载完成前拒绝出图，版本/指纹变更即失效，绝不回退默认矩阵。"""

    def __init__(self):
        self._store = {}
        self._state = {}   # loading | ready | invalid
        self._meta = {}

    def begin_load(self, key):
        self._state[key] = "loading"

    def put(self, key, profile):
        if not is_compatible(profile):
            raise ValueError(
                f"schema 不兼容: {profile.get('schema_version')} != {SCHEMA_VERSION}")
        if not verify_fingerprint(profile):
            raise ValueError("配置指纹校验失败，拒绝加载")
        old = self._store.get(key)
        if old is not None and compare_versions(
                profile["profile_version"], old["profile_version"]) < 0:
            raise ValueError("禁止回退到更旧版本的配置")
        self._store[key] = profile
        self._state[key] = "ready"
        self._meta[key] = {"loaded_versions":
                           self._meta.get(key, {}).get("loaded_versions", [])
                           + [profile["profile_version"]]}

    def get(self, key):
        """首帧安全：未就绪返回 None，由调用方丢帧或沿用上一就绪帧。"""
        if self._state.get(key) == "ready":
            return self._store[key]
        return None

    def state(self, key):
        return self._state.get(key, "missing")

    def invalidate(self, key=None):
        if key is None:
            self._store.clear()
            self._state.clear()
        else:
            self._store.pop(key, None)
            self._state.pop(key, None)

    def check_version(self, key, new_version):
        """配置版本切换时显式失效旧缓存。"""
        prof = self._store.get(key)
        if prof is None:
            return True
        if compare_versions(new_version, prof["profile_version"]) != 0:
            self.invalidate(key)
            return False
        return True

    def snapshot(self):
        return {k: {"state": self._state.get(k),
                    "version": (self._store[k]["profile_version"]
                                if k in self._store else None)}
                for k in set(self._store) | set(self._state)}


# --------------------------------------------------------------------------
# 融合
# --------------------------------------------------------------------------
def _correct_frame(frame, profile, lens_rho, cam_index):
    x = frame
    x = x * profile["white_balance"]["gains"][cam_index][None, None, :]
    x = x @ profile["color"]["matrix"][cam_index].T
    x = x * vignette_gain_map(profile["lens"]["vignette"][cam_index], lens_rho)
    x = x * profile["exposure"]["correction"][cam_index]
    shift = float(profile["rolling"]["row_shift"][cam_index])
    x = remap_rows(x, shift)
    return x


def merge_frames(bundle: dict, profile: dict, target_master_time: float,
                 synced: bool = True) -> dict:
    """按时间码取帧、逐机校正后在线性重叠区加权融合。

    synced=False 时模拟旧链路：各机按相同本地帧号取帧且不做校正，
    用于量化修复前后的接缝重影/色阶差异。
    """
    n = len(bundle["camera_ids"])
    layout = bundle["layout"]
    w, h, overlap = layout["width"], layout["height"], layout["overlap"]
    canvas_w = layout["canvas_width"]
    rho = calibrate_lens(bundle)["grid"]["rho"]
    tc = {"alpha": profile["timecode"]["alpha"],
          "beta": profile["timecode"]["beta"]}
    canvas = np.zeros((h, canvas_w, 3))
    weight = np.zeros((h, canvas_w, 1))
    naive_idx = int(round(target_master_time * profile["timecode"]["fps"]))
    naive_idx = max(0, min(len(bundle["frames"][0]) - 1, naive_idx))
    chosen = []
    for i in range(n):
        if synced:
            idx, t_local = select_frame_index(bundle, tc, i, target_master_time)
        else:
            idx, t_local = naive_idx, float("nan")
        chosen.append({"camera": bundle["camera_ids"][i], "frame_index": idx,
                       "local_time": t_local})
        frame = np.asarray(bundle["frames"][i][idx], dtype=np.float64)
        if synced:
            frame = _correct_frame(frame, profile, rho, i)
        x0 = layout["placement"][i]
        ramp = np.ones(w)
        ramp[:overlap] = np.linspace(0.0, 1.0, overlap)
        if i < n - 1:
            ramp[w - overlap:] = np.linspace(1.0, 0.0, overlap)
        canvas[:, x0:x0 + w] += frame * ramp[None, :, None]
        weight[:, x0:x0 + w] += ramp[None, :, None]
    weight = np.maximum(weight, 1e-9)
    merged = canvas / weight
    if synced:  # 统一拉到目标亮度（阵列级全局增益，单值不破坏一致性）
        target = profile["exposure"]["target"]
        luma = 0.2126 * merged[..., 0] + 0.7152 * merged[..., 1] \
            + 0.0722 * merged[..., 2]
        covered = weight[..., 0] > 0.0  # 重叠区 ramp 之和恒为 1
        scale = target / float(np.mean(luma[covered]))
        merged = np.clip(merged * scale, 0.0, 1.0)
    else:
        merged = np.clip(merged, 0.0, 1.0)
    return {"image": merged, "selected_frames": chosen, "synced": synced,
            "canvas_width": canvas_w}


def seam_disagreement(bundle: dict, merge_result: dict) -> dict:
    """量化相邻机接缝处的像素分歧（色阶/重影的综合度量）。"""
    layout = bundle["layout"]
    w, overlap = layout["width"], layout["overlap"]
    img = merge_result["image"]
    per_edge = []
    for i, j in _edges(bundle["graph"]):
        x0 = layout["placement"][i]
        strip_i = img[:, x0 + w - overlap:x0 + w]
        strip_j = img[:, x0 + w:x0 + w + overlap]
        per_edge.append(float(np.mean(np.abs(strip_i - strip_j))))
    return {"per_edge": per_edge,
            "mean": float(np.mean(per_edge)),
            "max": float(np.max(per_edge))}


# --------------------------------------------------------------------------
# 验证、指标、审计、确定性
# --------------------------------------------------------------------------
def validate_profile(profile: dict, bundle: dict) -> dict:
    n = len(bundle["camera_ids"])
    checks = []

    def add(name, passed, detail, severity="error"):
        checks.append({"name": name, "passed": bool(passed),
                       "detail": detail, "severity": severity})

    add("fingerprint", verify_fingerprint(profile),
        profile.get("fingerprint", "")[:12])
    add("schema_compatible", is_compatible(profile),
        f"schema={profile.get('schema_version')}")
    add("version_present",
        isinstance(profile.get("profile_version"), str),
        str(profile.get("profile_version")))
    m = np.asarray(profile["color"]["matrix"])
    add("matrix_shape", m.shape == (n, 3, 3), str(m.shape))
    add("matrix_finite", np.isfinite(m).all(), "finite")
    add("matrix_condition", np.max(np.linalg.cond(m)) < 60.0,
        f"cond={np.max(np.linalg.cond(m)):.2f}")
    g = np.asarray(profile["white_balance"]["gains"])
    add("wb_gains_positive", np.isfinite(g).all() and (g > 0).all(),
        f"range=[{g.min():.3f},{g.max():.3f}]")
    v = np.asarray(profile["lens"]["vignette"])
    add("vignette_finite", np.isfinite(v).all(), str(v.shape))
    a = np.asarray(profile["timecode"]["alpha"])
    add("clock_drift_sane", np.all(np.abs(a - 1.0) < 1e-3),
        f"max_ppm={np.max(np.abs(a - 1.0)) * 1e6:.1f}")
    b = np.asarray(profile["timecode"]["beta"])
    add("clock_offset_finite", np.isfinite(b).all(), "finite")
    e = np.asarray(profile["exposure"]["correction"])
    add("exposure_finite", np.isfinite(e).all() and (e > 0).all(),
        f"span={e.max() / e.min():.2f}x")
    fails = [c for c in checks if not c["passed"]]
    return {"ok": not fails, "checks": checks,
            "n_checks": len(checks), "n_fail": len(fails)}


def calibration_metrics(bundle: dict, profile: dict) -> dict:
    """与合成真值对比的精度指标（真实部署中对应标定靶/金标准回归）。"""
    n = len(bundle["camera_ids"])
    q_true = np.asarray(bundle["exposure"]["true_factors"])
    q_hat = np.asarray(profile["exposure"]["exposure_factor"])
    log_err = (np.log(q_hat) - np.log(q_true))
    log_err -= log_err.mean()  # 整体尺度不可观测，去掉 gauge 自由度
    ill_true = np.asarray(bundle["white_balance"]["illuminants"])
    ill_hat = np.asarray(profile["white_balance"]["illuminant_est"])
    wb_err = np.abs(np.log(ill_hat) - np.log(ill_true)).max()
    ph_true = np.asarray(bundle["shutter"]["phases_true"])
    ph_hat = np.asarray(profile["rolling"]["phases_seconds"])
    ph_err = (ph_hat - ph_true) - (ph_hat - ph_true).mean()
    a_true = np.asarray(bundle["timecode"]["alpha_true"])
    b_true = np.asarray(bundle["timecode"]["beta_true"])
    a_hat = np.asarray(profile["timecode"]["alpha"])
    b_hat = np.asarray(profile["timecode"]["beta"])
    color = calibrate_color(bundle)
    v_true = np.asarray(bundle["lens"]["vignette_true"])
    v_hat = np.asarray(profile["lens"]["vignette"])
    return {
        "exposure_log_rmse": float(np.sqrt(np.mean(log_err ** 2))),
        "exposure_max_ev_error": float(np.max(np.abs(log_err)) / math.log(2)),
        "white_balance_max_log_error": float(wb_err),
        "rolling_phase_rms_seconds": float(np.sqrt(np.mean(ph_err ** 2))),
        "rolling_phase_rms_rows":
            float(np.sqrt(np.mean(ph_err ** 2)) /
                  profile["rolling"]["line_time"]),
        "color_patch_rmse": color["mean_patch_rmse"],
        "color_condition": color["condition_number"],
        "vignette_param_rmse": float(np.sqrt(np.mean((v_hat - v_true) ** 2))),
        "clock_alpha_max_ppm_error":
            float(np.max(np.abs(a_hat - a_true)) * 1e6),
        "clock_beta_max_seconds_error":
            float(np.max(np.abs(b_hat - b_true))),
    }


def audit_cameraarray(bundle: dict, profile: dict,
                      merged_good: dict, merged_naive: dict) -> dict:
    validation = validate_profile(profile, bundle)
    metrics = calibration_metrics(bundle, profile)
    seam_before = seam_disagreement(bundle, merged_naive)
    seam_after = seam_disagreement(bundle, merged_good)
    thresholds = {
        "exposure_log_rmse": 0.05,
        "white_balance_max_log_error": 0.05,
        "rolling_phase_rms_rows": 1.0,
        "color_patch_rmse": 0.02,
        "clock_alpha_max_ppm_error": 25.0,
        "clock_beta_max_seconds_error": 0.01,
    }
    issues = []
    for name, limit in thresholds.items():
        if metrics[name] > limit:
            issues.append({"metric": name, "value": metrics[name],
                           "limit": limit, "severity": "error"})
    if not validation["ok"]:
        issues.append({"metric": "profile_validation",
                       "value": validation["n_fail"], "limit": 0,
                       "severity": "error"})
    if seam_after["mean"] >= seam_before["mean"]:
        issues.append({"metric": "seam_improvement",
                       "value": seam_after["mean"],
                       "limit": seam_before["mean"], "severity": "warn"})
    verdict = "fail" if any(x["severity"] == "error" for x in issues) \
        else ("warn" if issues else "pass")
    return {
        "verdict": verdict,
        "validation": validation,
        "metrics": metrics,
        "seam_disagreement_before": seam_before,
        "seam_disagreement_after": seam_after,
        "seam_reduction_ratio":
            seam_after["mean"] / max(seam_before["mean"], 1e-12),
        "issues": issues,
    }


def determinism_check(seed: int = 7) -> dict:
    """两次构建/校准/融合必须逐位一致，且配置指纹稳定。"""
    from ._synthetic import build_demo
    checks = []
    b1, b2 = build_demo(seed), build_demo(seed)
    same_scene = all(np.array_equal(np.asarray(b1["frames"][i][k]),
                                    np.asarray(b2["frames"][i][k]))
                     for i in range(len(b1["frames"]))
                     for k in range(len(b1["frames"][i])))
    checks.append({"name": "synthetic_scene", "passed": same_scene})
    p1, p2 = build_profile(b1), build_profile(b2)
    checks.append({"name": "profile_fingerprint",
                   "passed": p1["fingerprint"] == p2["fingerprint"]})
    t = b1["target_master_time"]
    m1 = merge_frames(b1, p1, t)["image"]
    m2 = merge_frames(b2, p2, t)["image"]
    checks.append({"name": "merged_pixels",
                   "passed": np.array_equal(m1, m2)})
    return {"deterministic": all(c["passed"] for c in checks),
            "checks": checks, "seed": seed}
