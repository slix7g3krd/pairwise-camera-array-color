# pairwise-camera-array-color

## 领域

游戏、图形与多媒体

## 主题

多相机阵列的颜色校准与曝光同步

## 六个问题域与修复入口

| 缺陷 | 修复函数 | 方法 |
| --- | --- | --- |
| 各机独立自动曝光，亮度差三档、接缝色阶 | `cac_exposure_sync` | 重叠区亮度对数比 `log q_i - log q_j = log(L_i/L_j)` 在机位邻接图上联合最小二乘，输出各机 EV 差与线性修正 |
| 白平衡各自为政，色温一冷一暖 | `cac_white_balance_solve` | 中性灰卡绝对锚点 + 相邻机重叠区色比边约束的加权联合求解，G 通道为基准解 R/B |
| 卷帘快门触发相位不同，运动物体错开数行 | `cac_rolling_shutter_align` | 由匹配行特征建立 `phase_i - phase_j = (r_j-r_i)·t_line` 线性方程，一次平差反演各机相位并给出逐行重采样偏移 |
| 单机独立 CCM，暗角/色差无联合校正 | `cac_color_matrix_calibrate` | 共标准色卡的块正规方程 + 数据强度归一化的相邻机平滑正则（矩阵按行=输出、列=输入约定），暗角径向 2/4 次项与横向色差一并拟合 |
| 本地晶振漂移，长录制后时间码累积、融合重影 | `cac_capture_timecode` | 对每机抗差拟合 `t_master = α·t_local + β`（两轮 3σ 剔野点），融合时反算同一主瞬间的各机本地取帧时刻 |
| 配置异步加载、版本切换缓存不失效、首帧错色 | `cac_profile_version` / `load_cameraarray` / `fallback_cameraarray` | 档案带 SHA256 指纹与语义化版本；未就绪不出图；指纹/schema 校验失败拒绝；版本切换显式失效；任何时刻不回退默认矩阵 |

## 模块结构

- `imaging/_synthetic.py` — 确定性合成数据，复现上述六类缺陷（同 seed 逐位可复现）
- `imaging/_core.py` — 求解器、校准档案 `ProfileCache`、融合、验证、审计
- `imaging/cameraarray.py` — 15 个公开 API；整数入参走确定性演示场景，dict 入参走完整数据包

## 测试

```bash
python -m pytest -q
```

- `tests/test_cameraarray.py` — 公开 API 契约（每个入口可调用且返回非 None）
- `tests/test_behavior.py` — 六类缺陷的实质性行为断言：与合成真值的误差落在噪声地板内、
  融合接缝分歧显著下降、缓存失效与首帧安全语义、30 个随机种子端到端审计全 pass、逐位确定性
