# BARC 5∶1　二维尖角矩形柱

[六页研究简报](reports/brief.pdf) · [18 页完整报告](reports/diagnostics.pdf) · [配网格和三分力的流场视频](figures/GridCompare.mp4) · [端面压差补图](reports/pressure_bands.pdf)

**Re_D = 1,000，0°，最终均匀来流。** 这是多级 RR3-LBM 的数值敏感性试验。十组主解使用 CPU 单精度，另有两条续算、两条同场分叉。单排通量回补组在 t* = 10 触发保护，未纳入统计。这里没有证明网格无关、GPU 结果等价或真实突风载荷精度。

![三级与四级前缘网格、涡量和三分力](figures/GridCompare300_small.png)

## 哪些比较值得复算

D 表示厚度，长边为 5D。单位跨度下阻力、升力均除以 qD，几何中心力矩除以 qD²。时间为 tU∞/D。升力谱列为去均值 Hann 谱在 St_D = 0.04–0.30 内的最高局部峰。标准差均扣除均值。

| 近壁格距 | 存储点 | 80–300 平均 CD | σD | σL | σM | 升力峰 | 300–520 平均 CD |
|---|---:|---:|---:|---:|---:|---:|---:|
| D/12 | 73,440 | 1.1021 | 0.2078 | 0.9897 | 0.7616 | 0.1244 | — |
| D/24 | 98,784 | 1.0403 | 0.1907 | 0.8063 | 0.9637 | 0.1295 | — |
| D/48 | 149,184 | 0.9734 | 0.2197 | 0.8149 | 0.9942 | 0.1358 | 0.9404 |
| D/32，另设布局 | 175,616 | 1.0331 | 0.2527 | 0.9705 | 1.1496 | 0.1170 | 0.9722 |

[Ohya 等，1992，表 1](https://doi.org/10.1017/S0022112092001472) 列出的同 Re 二维有限差分结果为平均 CD 1.04、St_D 0.117。边界与离散不同。D/32 还改变了外层间距和格速，单独分析。D/48 的两条分支从 t* = 80 的同一状态出发，仅改变四个顶点的八条有向擦角连线。在 135–245 窗内，平均 CD 变化 −6.45%。有限窗不足以判别哪种处理更准确。

- [网格与文献](docs/Re1000_mesh_notes.md) · [分区与时窗统计](docs/Re1000_findings.md) · [网格图](figures/01_mesh.png)
- [完整统计](data/results.csv) · [续算](data/extended_windows.csv) · [分叉](data/paired_windows.csv) · [排除项](data/status.csv)
- [14 条原始载荷记录](traces) · [算例参数与 SHA-256](traces/manifest.json) · [贴体有限体积网格](mesh/README.md)

## 在 CPU 上复核

从仓库根目录开始。推荐 Python 3.11–3.13。读取档案只需要 NumPy。运行短算还需要 C99 编译器，Windows 可以安装 ziglang 0.13，或设置 WINDLAB_CC 为编译器路径。

```sh
cd barc
python -m pip install "numpy>=2,<2.4"
python verify.py
python smoke.py
python -m mesh.build
```

verify.py 独立检查哈希、采样中点及段末时间、主表、100 个主统计窗、30 个续算窗、20 个分叉窗和两条各含 2,201 个位置的滑动均值。smoke.py 从零起算两个很短的三级与四级工况并检查角点和网格。mesh.build 生成四套 axes.npz 和 blockMeshDict 并复核离散算子。没有调用 OpenFOAM。

## 从头计算 LBM

以下命令仍在 barc 目录执行。不要复用已有的输出目录。预算为单次 CPU 墙钟秒数。暂停后可以用原命令加 --resume。结果写入 evidence/re1000，网格坐标在 runs/mesh，已发布的 traces 和 data 保持只读。

```sh
python -m research.re1000 --levels 3 --vertex closed --budget 6000
python -m research.re1000 --levels 4 --vertex closed --budget 6000
python -m research.screen1000 design32 --budget 6000
python -m research.extend1000 M4_closed --budget 6000
python -m research.extend1000 M3_design32 --budget 6000
python -m research.vertex_long1000 4 --budget 6000
```

主程序明确设置 Re_D = 1,000。公共配置函数也服务于其他 Re，单独调用时请显式指定 Re。其他对照分别使用 --levels 2、三级 --vertex pass、research.controls1000 的 u020、u030、stretch 及 research.compare_reflux 的 --method wider、spread。续算需要原工况的终止检查点。同场分叉需要配对的三级或四级 t* = 80 检查点，公开驱动在起算时自动保存。完成上述两个 closed 算例后，可用以下命令复核 CPU 或可选的 CuPy CUDA 短回放。

```sh
python -m research.probe1000 --backend cpu --bins 5 --out runs/check_cpu.json
python -m research.probe1000 --backend cuda --bins 5 --out runs/check_cuda.json
```

分叉驱动在当前检查点上重建最初 10 个区间的对照值，并用两个控制体独立核查动量。归档时程属于原始 CPU 实验。不同硬件和编译器可能导致长时轨迹相位偏离。完整壁面数组、分布函数检查点和所有快照未放入 Git。报告中提到的本地交接目录与此处公开目录不同。端面分区表和图片可直接读取，重新积分压力需要自行生成壁面历史。

## Scope

The cylinder benchmark at the repository root and this 5:1 rectangle have different kernels, geometry and force conventions. The rectangular-cylinder results are CPU simulations. The scripts test reproducibility of the recorded statistics, including the effect of a corner intervention under identical initial conditions. They do not establish grid convergence. Treat the FVM meshes as an independent starting point for cross-method verification.
