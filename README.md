# pairwise-camera-array-color

## 领域

游戏、图形与多媒体

## 主题

多相机阵列的颜色校准与曝光同步

## 说明

曝光同步、白平衡联合求解、卷帘相位对齐。

初始状态下 `imaging/cameraarray.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
