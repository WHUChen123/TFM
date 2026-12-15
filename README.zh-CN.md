# 探针引导的表格基础模型上下文压缩

[English](README.md) · [实验协议与全部数据规模](docs/protocol.md) · [实验参数](protocol.json)


## 1. 在 Windows 上快速检查

进入项目根目录，使用 Python 3.13 和 PowerShell。需要 curl，编译 hnswlib 需要 C++ 编译器。以下命令直接调用虚拟环境中的解释器，无需调整 PowerShell 执行策略。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
& $py -m data_prep.prepare wdbc
& $py -m pgcc.verify wdbc
& $py -m pgcc.run --model demo --quick --methods full global vip ours --figures
& $py -m pgcc.report --checks
~~~

安装依赖后，单元测试可离线运行。准备 WDBC 需联网或预先将 `wdbc.data` 放在 `data/wdbc/raw/`。示例使用高斯朴素贝叶斯，结果位于 `results/checks/paper/report/measurements.csv`。`--quick` 仅适用于 WDBC，`--limit 2` 可在其他数据集上仅测试前两个批次。

## 2. 使用真实模型

建议给每种模型单独建环境。以 TabDPT 为例，在同一目录执行以下命令。

~~~powershell
python -m venv .venv-tabdpt
$py = ".\.venv-tabdpt\Scripts\python.exe"
& $py -m pip install -r requirements/tabdpt.txt
& $py -m pgcc.models tabdpt
& $py -m pgcc.run --model tabdpt --device cpu --datasets wdbc --quick --methods full global vip ours
& $py -m pgcc.report --checks
~~~

将命令中的 `tabdpt` 换成 `tabpfn35` 或 `tabiclv2` 可运行另外两个模型。先按模型提供方要求取得访问权限，受限权重需在本机登录 Hugging Face。已有权重时可以跳过下载并在运行命令后加 `--checkpoint "权重文件路径"`。版本和 SHA-256 校验见 [models.py](pgcc/models.py)。

在 WDBC 以外的数据集运行 VIP-COP 时，需要另外取得[上游代码压缩包](https://anonymous.4open.science/api/repo/VIP-COp/zip)。请先检查其使用条款和代码，再将原始 ZIP 放在 `weights/vipcop_author.zip`，也可通过 `VIPCOP_ZIP` 环境变量指定。程序会检查固定的 SHA-256。缺少上游代码时，可先从命令的 `--methods` 中去掉 `vip`。若 600 秒内没有完成一轮优化，程序会明确记录失败。

## 3. 完整实验

推荐在 Linux GPU 服务器上按 [英文说明](README.md) 安装与硬件匹配的 PyTorch 2.11.0。原文报告使用 CUDA 13.0。数据准备只需执行一次，预留数十 GB 磁盘空间。以下命令中的 `python` 表示相应环境里的 Python。

~~~bash
python -m data_prep.prepare all
python -m pgcc.verify
~~~

在每个模型对应的环境中依次运行相应的一行。使用相同的 `data` 和 `results` 目录，测时期间独占设备。

~~~bash
python -m pgcc.run --model tabpfn35 --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.run --model tabiclv2 --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.run --model tabdpt --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.report --strict
~~~

- 仅运行论文的五个计时数据集时，用 `--datasets timed`。首次运行会实测当前设备的延迟网格并缓存，重复执行时会复用已经完成且配置一致的任务。修改代码或配置后请通过 `--output` 指定新目录。
- `python -m pgcc.report` 可汇总部分结果。加上 `--strict` 后会检查 15 × 3 × 4 共 180 项主实验是否齐全。空缺项列在 `missing.csv`。
- `results/runs/paper/report/` 下的 `table1.csv`、`table2.csv` 和 `means.csv` 分别保存上下文规模、错误数和跨数据集均值。某个模型的五个计时数据集所需实验齐全时，还会生成对应的 `fig2.pdf`、`fig3.pdf` 和绘图数据。
- 每次运行保留最终划分 `indices.npz`、预测 `test.npz`、逐批记录 `requests.jsonl` 和调用记录 `audit.json`。汇总时会核对错误数、批次耗时和上下文中位数。测试标签仅用于数据划分和结果评估。


