# 探针引导的表格基础模型上下文压缩

[English](README.md) · [实验协议与全部数据规模](docs/protocol.md) · [实验参数](protocol.json)

本项目根据论文 *Probe Guided Context Compression for Efficient Inference in Tabular Foundation Models* 和研究代码整理。包含 15 个数据集、三种冻结模型、四种方法，以及图 2 的消融实验和图 3 的容差实验。

**验证范围**　15 个数据集均已核对 Full、探针和测试划分。三种真实模型均在 CPU 上用快速延迟网格跑完了 WDBC 的 96 个测试样本。完整 GPU 实验尚未重跑，仓库不附带历史成绩。测得的延迟会影响子表选择，也可能改变错误数。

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

## 4. 与论文核对时需要注意

1. 默认采用 `--split paper`。先从历史池构造 Full，只有历史行数超过 10,000 时才采样到 10,000 行，并在该分支将超过 500 的特征数降到 500。因此 Gisette 仍为 4,464 × 5,000。再从 Full 内分层抽出 P，剩余为 U。原始划分中的预留探针不再参与此模式。使用 `--split separate` 可单独检查从 Full 外预留探针的影响。汇总时也需带上该参数。
2. WDBC 在表 1 的三个固定基线都为 313 × 30，固定基线直接使用全表。Ours 在其中留出 64 个探针，可选行只剩 249。该差异会影响比较，WDBC 也不会触发 VIP-COP 优化器。
3. 新版 Webspam 与 IJCNN1 的原始实验划分未随旧代码提供。这里采用 LIBSVM 官方数据，各留 4,096 行测试，具体规则见[协议说明](docs/protocol.md)。没有将此前的 KDD 结果替换名称后沿用。
4. Ours 的真实探针标签只用于分层划分。互信息排序、参考上下文以及检索都来自 U。VIP-COP 使用带标签的 P 进行优化。动态方法不要求每个批次都压缩到 1,024 × 128。
5. 批大小为 16，错误数包含最后不足 16 个样本的批次。延迟排除首批和尾部不完整批次，仅对指定的五个数据集等权平均。固定基线的一次性拟合与优化开销单独计入 `setup_s`。

仓库不包含数据、权重、上游优化器、论文 PDF 或历史日志。项目源码许可证尚待选择，第三方代码、模型及数据各自适用其提供方的条款。
