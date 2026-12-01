"""确定性合成数据：模拟多相机阵列的六类典型缺陷。

所有随机量来自 ``numpy.random.default_rng(seed)``，同 seed 逐位可复现，
供校准算法、流水线和确定性测试使用，不依赖任何外部素材。
"""
from __future__ import annotations

import numpy as np

N_CAM = 5
FRAME_H = 72
FRAME_W = 96
OVERLAP = 24
FPS = 30.0
LINE_TIME = 1.0 / (FPS * FRAME_H)  # 卷帘快门单行读出时间（秒）
N_FRAMES = 8
MOVING_VX = 120.0  # 运动物体横向速度 px/s


def _scene_canvas(width: int, height: int, master_time: float,
                  line_time: float, phase: float) -> np.ndarray:
    """渲染全局场景在某机位各行曝光时刻的样子（含卷帘时间效应）。

    返回 height x width x 3 的线性 RGB 场景辐照度（未经相机处理）。
    运动亮条的横坐标随 *行曝光时间* 变化，以此模拟卷帘快门逐行采样。
    """
    canvas = np.zeros((height, width, 3), dtype=np.float64)
    xs = np.arange(width)[None, :]
    ys = np.arange(height)[:, None]
    # 静态背景：横向梯度 + 两条静态色带
    grad = 0.25 + 0.35 * xs / max(width - 1, 1)
    canvas[..., 0] = grad
    canvas[..., 1] = grad * 0.95
    canvas[..., 2] = grad * 1.05
    band0 = (ys % 24 < 6)
    canvas[band0[..., 0], :] = np.array([0.65, 0.25, 0.2])
    band1 = ((ys + 12) % 24 < 5)
    canvas[band1[..., 0], :] = np.array([0.2, 0.55, 0.6])
    # 运动物体：亮竖条，位置取决于该行的实际曝光时刻
    row_time = phase + np.arange(height) * line_time
    obj_x = 10.0 + MOVING_VX * (master_time + row_time)
    diff = np.abs(xs - obj_x[:, None])
    obj_mask = diff < 4.0
    canvas[obj_mask] = np.array([0.95, 0.9, 0.4])
    return np.clip(canvas, 0.0, 1.0)


def build_demo(seed: int = 7) -> dict:
    """构建一个 5 机位阵列的完整缺陷场景。"""
    rng = np.random.default_rng(int(seed))
    n = N_CAM
    camera_ids = [f"c{i}" for i in range(n)]
    placement = [i * (FRAME_W - OVERLAP) for i in range(n)]
    canvas_w = FRAME_W + (n - 1) * (FRAME_W - OVERLAP)

    edges = [(i, i + 1, OVERLAP / FRAME_W) for i in range(n - 1)]
    graph = {"edges": edges, "n": n}

    # --- 1. 曝光：各机自动曝光独立，log 域随机散开，最大可差三档 ---
    log_q = rng.normal(0.0, 0.55, n)
    q_true = np.exp(log_q)  # 各机真实曝光增益（线性）
    scene_luma = rng.uniform(0.3, 0.7, n - 1)
    luma_obs = {}
    for k, (i, j, _w) in enumerate(edges):
        s = scene_luma[k]
        luma_obs[(i, j)] = (
            float(s * q_true[i] * (1.0 + rng.normal(0, 0.01))),
            float(s * q_true[j] * (1.0 + rng.normal(0, 0.01))),
        )
    exposure = {"luma": luma_obs, "true_factors": q_true, "target": 0.5}

    # --- 2. 白平衡：各机 AWB 估计的光源一冷一暖 ---
    u = rng.normal(0.0, 0.12, n)           # log(R/G)
    v = -u + rng.normal(0.0, 0.04, n)      # log(B/G)，反向漂移制造冷暖对立
    illuminants = np.stack([np.exp(u), np.ones(n), np.exp(v)], axis=1)
    # 阵列共享的中性灰卡：各机在灰卡上测到的 RGB 即各自光源颜色（带噪声）。
    # 灰卡是绝对锚点，解决纯图方程的 gauge 自由度（只能恢复机间相对差的问题）。
    neutral_observed = illuminants * (1.0 + rng.normal(0, 0.01, illuminants.shape))
    # 相邻机重叠区的颜色比对数观测 log(I_i / I_j)（带测量噪声），供图方程使用。
    edge_color_ratios = {}
    for i, j, _w in edges:
        edge_color_ratios[(i, j)] = (
            np.log(illuminants[i] / illuminants[j])
            + rng.normal(0, 0.01, 3))
    white_balance = {"illuminants": illuminants,
                     "neutral_patch": neutral_observed,
                     "edge_color_ratios": edge_color_ratios}

    # --- 3. 卷帘快门：触发相位随机，相邻画面错开数行 ---
    phases_true = rng.normal(0.0, 0.8 * LINE_TIME, n)
    phases_true[0] = 0.0
    shutter = {"line_time": LINE_TIME, "height": FRAME_H,
               "phases_true": phases_true, "features": {}}
    for i, j, _w in edges:
        r_j = rng.uniform(5, FRAME_H - 5, 12)
        r_i = (phases_true[j] + r_j * LINE_TIME - phases_true[i]) / LINE_TIME
        r_i += rng.normal(0, 0.15, r_j.shape)
        shutter["features"][(i, j)] = np.stack([r_i, r_j], axis=1)

    # --- 4. 颜色：单机独立 CCM + 镜头暗角 + 横向色差 ---
    k_patch = 24
    patches = rng.uniform(0.05, 0.95, (k_patch, 3))
    m0 = np.array([[0.92, 0.06, 0.02],
                   [0.05, 0.90, 0.05],
                   [0.02, 0.08, 0.90]])
    matrices_true = []
    patches_observed = []
    for i in range(n):
        perturb = rng.normal(0, 0.04, (3, 3))
        np.fill_diagonal(perturb, rng.normal(0, 0.02, 3))
        m_i = m0 @ (np.eye(3) + perturb)
        matrices_true.append(m_i)
        # 白平衡归一化后的观测：raw / 光源增益，再经相机色矩阵
        normed = patches / illuminants[i][None, :]
        obs = normed @ m_i.T + rng.normal(0, 0.004, patches.shape)
        patches_observed.append(obs)
    color = {"patches_target": patches,
             "patches_observed": patches_observed,
             "matrices_true": np.stack(matrices_true)}

    rho = np.linspace(0.0, 1.0, 15)
    vign_true = np.empty((n, 3, 2))
    ca_true = np.empty((n, 3))
    flatfield, ca_points = [], []
    for i in range(n):
        a = rng.uniform(-0.35, -0.20, 3)
        b = rng.uniform(-0.10, 0.00, 3)
        vign_true[i, :, 0] = a
        vign_true[i, :, 1] = b
        vals = 1.0 + a[None, :] * rho[:, None] ** 2 + b[None, :] * rho[:, None] ** 4
        vals += rng.normal(0, 0.004, vals.shape)
        flatfield.append({"rho": rho, "values": vals})
        delta = np.array([rng.uniform(0.002, 0.006), 0.0,
                          rng.uniform(-0.006, -0.002)])
        ca_true[i] = delta
        r_g = np.linspace(5.0, FRAME_H / 2, 20)
        rho_g = r_g / (FRAME_H / 2)
        pts = {"r_green": r_g, "channels": []}
        for c in range(3):
            r_c = r_g * (1.0 + delta[c] * rho_g ** 2) + rng.normal(0, 0.04, r_g.shape)
            pts["channels"].append(r_c)
        ca_points.append(pts)
    lens = {"flatfield": flatfield, "ca_points": ca_points,
            "vignette_true": vign_true, "ca_true": ca_true}

    # --- 5. 时间码：本地晶振漂移 + 上电偏移，长录制后累积 ---
    # 上电相位差控制在一个帧周期内（硬件触发的典型量级），
    # 而晶振 ppm 级漂移随录制时长线性累积，逐渐成为主时钟分歧的主导项。
    ppm = rng.normal(150.0, 80.0, n)
    alpha_true = 1.0 + ppm * 1e-6
    beta_true = rng.normal(0.0, 0.25 / FPS, n)
    pulses = []
    for i in range(n):
        t_local = np.linspace(0.0, 600.0, 12)
        t_master = alpha_true[i] * t_local + beta_true[i]
        t_master += rng.normal(0, 5e-4, t_local.shape)
        pulses.append(np.stack([t_local, t_master], axis=1))
    frame_local_times = [np.arange(N_FRAMES) / FPS for _ in range(n)]
    timecode = {"pulses": pulses, "alpha_true": alpha_true,
                "beta_true": beta_true, "fps": FPS,
                "frame_local_times": frame_local_times}

    # --- 6. 实际帧：逐行卷帘时间 + 色温 + 暗角 + 曝光差异 ---
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W]
    rho_mesh = np.sqrt(((xx - FRAME_W / 2) / (FRAME_W / 2)) ** 2
                       + ((yy - FRAME_H / 2) / (FRAME_H / 2)) ** 2)
    frames = []
    for i in range(n):
        cam_frames = []
        a, b = vign_true[i, :, 0], vign_true[i, :, 1]
        gain = 1.0 + a[None, None, :] * rho_mesh[..., None] ** 2 \
            + b[None, None, :] * rho_mesh[..., None] ** 4
        for t_local in frame_local_times[i]:
            t_master = alpha_true[i] * t_local + beta_true[i]
            full = _scene_canvas(canvas_w, FRAME_H, t_master,
                                 LINE_TIME, phases_true[i])
            frame = full[:, placement[i]:placement[i] + FRAME_W, :].copy()
            frame = frame * illuminants[i][None, None, :]   # 光源冷暖
            frame = frame @ matrices_true[i].T              # 相机色响应
            frame = frame * gain                            # 镜头暗角
            frame = frame * q_true[i]                       # 曝光差异
            frame += rng.normal(0, 0.003, frame.shape)
            cam_frames.append(np.clip(frame, 0.0, 1.0))
        frames.append(cam_frames)

    return {
        "seed": int(seed),
        "camera_ids": camera_ids,
        "layout": {"placement": placement, "width": FRAME_W,
                   "height": FRAME_H, "overlap": OVERLAP,
                   "canvas_width": canvas_w},
        "graph": graph,
        "exposure": exposure,
        "white_balance": white_balance,
        "shutter": shutter,
        "color": color,
        "lens": lens,
        "timecode": timecode,
        "frames": frames,
        "target_master_time": 3.0 / FPS,
    }
