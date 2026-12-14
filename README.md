# CFD2POD GPU-LBM · 圆柱与矩形柱绕流

## 5∶1 锐角矩形柱，Re_D = 1,000

新增 [BARC 复算入口](barc/README.md) · [六页简报](barc/reports/brief.pdf) · [网格与涡量视频](barc/figures/GridCompare.mp4) · [统计结果](barc/data/results.csv)。

十组二维多级 RR3-LBM 主算例、两条连续续算与两条同场分叉均由 CPU 计算。近体格距从 D/24 细化到 D/48 后，首段平均阻力降低 6.43%，阻力标准差增加 15.18%。尖角处理和取样时段均有显著影响，当前未通过网格无关性验证。进入 `barc` 后可用 `python verify.py` 独立复算时程。

![BARC 网格、涡量及三分力对照](barc/figures/GridCompare300_small.png)

## 圆柱绕流基准 v0.1.0

[Open in Colab](https://colab.research.google.com/github/syzhaoln-stack/cfd2pod-gpu-lbm/blob/v0.1.0/cylinder_colab.ipynb) · [Download v0.1.0](https://github.com/syzhaoln-stack/cfd2pod-gpu-lbm/archive/refs/tags/v0.1.0.zip) · [MIT License](LICENSE)

Reproduce the two-dimensional cylinder benchmark on an NVIDIA GPU, or recompute the published force statistics from the four bundled CSV files on a CPU. The Colab notebook runs Re=100 and plots the force histories. English reference values and acceptance criteria are in the [benchmark notes](examples/traces/README.md).

用一张 NVIDIA GPU 复算二维圆柱绕流，得到阻力、升力、力矩时程及涡脱落频率。首版提取自 CFD2POD 自研求解器，公开算例为直径雷诺数 20、40、100、200。推荐从 **Re=100** 开始，可以在升力时程中看到周期性脱涡。

## 在自己的电脑上运行

下载上方 ZIP 并解压，或者克隆固定版本。在含有 `pyproject.toml` 的目录打开终端。使用 Python 3.10–3.13，建议在新的虚拟环境中安装。

```sh
git clone --branch v0.1.0 --depth 1 https://github.com/syzhaoln-stack/cfd2pod-gpu-lbm.git
cd cfd2pod-gpu-lbm
```

```sh
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux 使用 `source .venv/bin/activate`。Windows 也可以直接把下面的 `python` 换成 `.\.venv\Scripts\python.exe`。GPU 计算需要兼容 CUDA 12 的 NVIDIA 驱动。Linux 还需安装带 NVRTC 的 CUDA 12 工具包。Windows 安装选项会安装所需的 CUDA 运行库。[CuPy 安装说明](https://docs.cupy.dev/en/v13.6.0/install.html)

```sh
python -m pip install ".[cuda12]"
python -m cfd2pod_lbm.check_kernel
python -m cfd2pod_lbm.benchmark --re 100 --out runs/re100
```

最后一条命令推进 80,000 步并自动复核输出。终端显示 `PASS` 或 `FAIL`，失败时返回非零退出码。输出位于 `runs/re100/`：

| 文件 | 内容 |
|---|---|
| `self_re100.csv` | 每行依次为无量纲时间、阻力系数、升力系数、绕圆心力矩系数。正升力向上，正力矩顺时针。 |
| `self_re100.json` | 雷诺数、网格、步数、GPU、软件版本、峰值马赫数和耗时。 |
| `validation.json` | 由 CSV 重算的统计量、对照值及每一项检查的结果。 |

运行全部工况，用新的输出目录便于保留各次结果。

```sh
python -m cfd2pod_lbm.benchmark --re 20 40 100 200 --out runs/four_cases
```

## 仅用 CPU 复核已有时程

仓库自带四组原始数值时程。安装基础包后可以重新计算每个工况的平均阻力、升力波动和周期。此路径不需要显卡。

```sh
python -m pip install .
python -m cfd2pod_lbm.validation --input examples/traces --re 20 40 100 200
```

| Re（按直径） | 随附时程平均阻力 | 升力波动 RMS | 脱涡 St | 文献平均阻力 | 文献 St |
|---:|---:|---:|---:|---:|---:|
| 20 | 2.1493 | <0.00001 | 稳态 | 2.200 | — |
| 40 | 1.6019 | <0.00001 | 稳态 | 1.620 | — |
| 100 | 1.3922 | 0.2318 | 0.1684 | 1.383 | 0.1719 |
| 200 | 1.3782 | 0.4335 | 0.2008 | 1.389 | 0.2024 |

阻力与 St 参照 Karasuer 和 Sezer-Uzol。Re=100、200 的升力波动另与 Qu 等的二维计算比较，参考值分别为 0.2224、0.4678。升力波动 RMS 先扣除时间均值。判定容差是本项目为该组基准选取的回归标准，具体定义见时程说明。Re=200 的比较限于二维解。真实圆柱尾流约在 Re=188.5 出现三维失稳。高 Re 箱梁、表面风压与 POD 的物理精度需要各自的验证。[时程与判据](examples/traces/README.md) · [圆柱参考论文](https://zenodo.org/records/11619627) · [三维转捩研究](https://doi.org/10.1017/S0022112096002777)

## 在 Colab 查看时程

打开文首的 **Open in Colab**，选择 GPU 运行时并执行全部单元。安装单元从公开的 v0.1.0 标签获取源码，随后重新运行 Re=100 并绘制阻力与升力时程。也可以在仓库根目录使用本地 Jupyter 和 Matplotlib 执行[同一份 notebook](cylinder_colab.ipynb)。

## 数值设置

格子速度 0.05，每直径 16 格，计算域为 40D × 30D，圆心距入口 10D，展向单层。使用 D3Q19 双松弛时间碰撞、Bouzidi 圆弧插值反弹和逐链动量交换测力。上下边界滑移，进出口设有缓冲层。来流在 2.5 个对流时间内平滑启动，并加入可重复的微小扰动。总时长为 250 个对流时间，统计取最后 100 个。每次记录对相邻两步的力取平均，时间列位于两步中点。频率按升力向上过零间隔计算，稳态工况不报告频率。
