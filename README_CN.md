# DropJudge 中文复现指南

[English](README.md) · [论文数据与图表来源](paper/README.md) · [实验执行顺序](docs/REPRODUCING.md) · [原始源码 DOI](https://doi.org/10.5281/zenodo.25710705)

本文研究无人机投递前的车辆占用筛查。对同一批初步放行区域，给三种策略同样的复核名额，比较它们消除了多少误放，又损失了多少阴性区域的正常放行。所有结果来自离线图像，未测量实际投递事故或转交确认后的最终结果。

## 第一步，复算论文主要结论

在 GitHub 上点 **Code → Download ZIP** 后解压，或克隆本仓库。在能同时看到 README.md 和 paper 文件夹的目录打开终端。使用 **Python 3.12** 运行以下命令。此步骤只用标准库，无需 GPU、原图、模型或外部服务。

```sh
python -B paper/replay.py
```

程序核对输入摘要，再检验 HazyDet 开发集结果、三组评估样本的配对统计和人工审核一致性，最后在临时目录重建 6 张表。成功运行后能看到以下四行。

```text
Verified 6 development summaries, 5 folds and 3,221 within-image pairs from 108 images.
Verified 24 frozen contrasts, 396 leave-one-group-out rows and 4 reviewer agreement measures.
Verified 3 Lithuania contrasts and 21 leave-one-group-out rows.
Rebuilt all six tables.
```

## 第二步，保存图表

输出位置要选仓库之外尚不存在的新目录。按需选择一条命令。

|需要的结果|命令|
|---|---|
|6 张 LaTeX 表| `python -B paper/replay.py --out ../dj-tables` |
|6 张表及图 3–7| `python -B paper/replay.py --figures --out ../dj-charts` |
|6 张表及全部 7 张图| `python -B paper/replay.py --stvd-val "D:/STVD/val" --out ../dj-full` |

绘图前先执行 `python -m pip install -r paper/requirements.txt`。验证环境为 Windows，需安装 Arial、Times New Roman、Calibri 和 Georgia 字体。图 1 和图 2A 还需从 [STVD v1](https://doi.org/10.5281/zenodo.11468690) 获取原图和标注，将命令中的路径换成实际存放 images 和 labels 两个子目录的 val 目录。图 1 展示旧策略案例，图 2A 是示意，图 2B 使用 UAVDT 汇总计数。[来源和授权](paper/README.md#run-offline)请随图片保留。

## 第三步，核对方向和分母

中间四列为阳性区域中仍然放行的数量，越少越好。最后一列为 Risk 相对 Score 多保留的阴性放行数量，正数表示可用性增加。只有 Original、Score、Risk 使用视觉复核名额。

|样本|每种策略名额|阳性分母|D1|Original|Score|Risk|阴性放行差|
|---|---:|---:|---:|---:|---:|---:|---:|
|UAVDT|2,299|3,273|122|87|85|55|−7|
|EVD4UAV|890|960|16|12|6|9|+13|
|立陶宛|993|1,291|1|0|1|0|+31|

UAVDT 曾用于选择排序规则。EVD4UAV 和立陶宛采用候选参考，立陶宛基线仅出现 1 个阳性误放。请结合[完整分母和分组区间](paper/README.md#data-and-verification-scope)解读，不可据此承诺实际投递安全或跨场景始终领先。

## 何时需要额外文件

- **训练门控模型**。见 [HazyDet 开发与训练](paper/development/README.md)。提供五折训练、独立验证和九项测试的代码。重新拟合还要有匹配指纹的 RRG-01 和 Phase 3 两个历史输入包。
- **从原图重跑检测和复核**。按[阶段说明](docs/REPRODUCING.md)和[运行环境](docs/ENVIRONMENTS.md)准备原始 D1 权重、Qwen 模型、数据、查询清单与冻结输入。公开仓库不含权重和逐区域私有参考。
- **复核人工一致性**。公开[匿名列联计数](paper/data/RRG12AB/04_Data/audit_contingencies.tsv)支持复算。原始审核表与关联信息不公开。
- **版本选择**。[v1.0.0](https://doi.org/10.5281/zenodo.25710705) 是早期源码归档，未含后加的 paper 目录。复算时记录实际使用的提交号或新版 DOI。

若提示找不到 paper/replay.py，先检查当前目录和下载的版本。摘要校验失败请恢复原文件。输出目录已存在时请更换路径。字体未安装时可先运行只制表的命令。

---

## 原始实验归档

本仓库保存航拍图像查询区域的车辆占用判断和有限预算视觉复核实验源码。它不是部署许可或实地安全验证。

## 方法

D1 综合整图和局部检测，输出放行、拒绝放行和待确认。M1 将五项整图画质特征和七项检测特征输入原冻结五折模型；达到原门限的票数不少于三票时，将原 D1 放行转为待确认，不反向恢复已有拦截。Original 以原 Router 选点经过 M1 门控后的数量确定预算 `K`，不补位；Score 在共同候选池按 D1 全精度分数排序；Risk（M1_RISK_SV）按五折概率与阈值比值的平均值排序。各支路同预算，按各阶段冻结规则打破平分。

Qwen S-V 使用冻结的全图和局部双视图、提示词与严格响应结构；共享任务去重。有效 `yes` 可撤回放行，`no` 保持放行，`unsure` 或无效内容依合同进入待确认。传输失败不会当作阴性。

## 查阅与复现

- [实验目录与执行顺序](docs/REPRODUCING.md)：RRG-09、RRG-11、RRG-12A、RRG-12B、R5 和立陶宛验证。各快照保留原相对目录，不重新实现缺失算法。
- [环境与权重](docs/ENVIRONMENTS.md)：D1 宿主及 Qwen 专用环境分别核对。大权重不入库，只保留已有版本身份和摘要。
- [数据与覆盖限制](docs/ARCHIVE_SCOPE.md)：使用 UAVDT、EVD4UAV、立陶宛发布数据的既有来源与锁定口径。原图、原标注、解盲参考、人工工作簿及其匿名关联表不在仓库。
- [统计与图表](analysis/README.md)：配对指标、来源组 Bootstrap、留一组、固定动作敏感性和论文绘图入口。只报告有对应分母的指标，不将未决当作阴性。
- [源码清单](docs/SOURCE_MANIFEST.tsv)：每项记录原始来源、字节数及 SHA-256。

仓库可直接做源码完整性与合成 CPU 检查：

```sh
python3 -B tests/verify_archive.py
bash tests/run_offline_cpu.sh
```

完整复现仍需通过保管流程取得原始数据及锁定中间件。检测与模型推理必须另有授权；在锁定无标签预测前，不得把解盲材料交给盲态账户。历史面板、跨数据集补充评价和来源独立性证据要分开解释。没有为本归档擅自添加开源许可证。
