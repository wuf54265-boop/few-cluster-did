# 少处理聚类下双重差分检验的有限样本表现 —— 复现仓库

Finite-Sample Performance of Difference-in-Differences Tests with Few Treated Clusters

本仓库包含论文全部模拟与实证代码及所用汇总数据，可从零复现论文中的基准估计、推断比较与蒙特卡洛结果。

## 一、数据来源

主面板 `data/panel_merged.csv`（31 个省级行政区 × 2010—2023 年 = 434 行，无缺失），由以下两套公开出版物逐年合并而成：

1. 水利部《中国水资源公报》2011—2023 各年版，"各省级行政区供水量和用水量"表；
2. 国家统计局《中国统计年鉴》2010—2023 各年版，"资源与环境"章"供水用水情况"表。

**合并规则**：2011 年与 2016—2022 年取公报值；2010 年、2012—2015 年及 2023 年取年鉴值；两源重叠的年份以公报为准。逐指标的公报/年鉴取值对照见 `data/口径对照.csv`，来源与口径的完整记录见 `data/源说明.md`。

税额数据 `data/tax_rates.csv`（10 省 × 生效年份的水资源税最低平均税额）整理自公开政策文件：财税〔2016〕55号《水资源税改革试点暂行办法》、财税〔2017〕80号等，每行附来源文号与官方 URL。

`data/va.csv` 为分省工业增加值骨架（31 省 × 14 年），**数值列全部为空**。这是主动选择而非遗漏：公报"万元工业增加值用水量"使用全部工业增加值口径，而公开渠道可得的是规模以上工业口径，二者不可混用，故第三被解释变量弃用、不做指数倒推。详见 `data/va_说明.md`。

## 二、文件结构

```
repo/
├── code/
│   ├── p2b_event_study.py      # 数据合并校验、基准 DID、事件研究、平行趋势检验、描述统计
│   ├── p3_inference.py         # 三种推断方法（naive / WCB / RI）比较、事件研究推断
│   ├── p3b_montecarlo.py       # 主蒙特卡洛（WCB/RI size 与功效）
│   ├── p3c_montecarlo.py       # 支柱一/支柱二：推断 size 的 m 网格（mc_boundary 等）
│   ├── p3c_pillar1_gw.py       # 支柱一的真 y_gw 版（mc_infer_size_m_gw.csv）
│   └── （五个脚本相互依赖：p3*/p3b*/p3c* 导入 p2b；p3c_pillar1_gw 另导入 p3c）
├── data/
│   ├── panel_merged.csv        # 主面板（31 省 × 2010—2023，含全部变量）
│   ├── tax_rates.csv           # 水资源税最低平均税额（附来源文号与 URL）
│   ├── 口径对照.csv            # 公报 vs 年鉴逐指标对照
│   ├── 源说明.md               # 数据来源、抓取与合并过程完整记录
│   ├── va_说明.md              # va.csv 空列的原因说明
│   └── va.csv                  # 分省工业增加值骨架（数值列全空，见 va_说明.md）
└── README.md
```

所有脚本均以自身文件位置为基准解析输入/输出路径（`analysis/` 由脚本自动创建于仓库根目录），在任意工作目录下运行均可。

## 三、运行环境

- Python 3.13.14（版本锁定见 requirements.txt；pandas 为必需依赖，未锁定版本）
- 第三方库（以脚本实际 `import` 为准，已逐文件核验）：
  `numpy`、`pandas`、`statsmodels`（p2b/p3）、`matplotlib`（p2b）、`scipy`（p3c）。
- 可选：`fontTools`——仅用于 p2b 的中文字体子集化（Windows 下图内中文渲染）；
  缺失时脚本自动回退到系统字体，不影响任何数值结果。

## 四、复现步骤

按脚本编号顺序运行（每个脚本独立完成自证并打印关键校验输出）：

```bash
python code/p2b_event_study.py     # 第 1 步：构建 analysis/panel_analysis.csv、基准 DID、事件研究
python code/p3_inference.py        # 第 2 步：naive / WCB / RI 推断比较
python code/p3b_montecarlo.py      # 第 3 步：主蒙特卡洛
python code/p3c_montecarlo.py      # 第 4 步：m 网格（含附录表 A8 对应的 mc_boundary.csv）
python code/p3c_pillar1_gw.py      # 第 5 步：真 y_gw 版支柱一（依赖第 1、4 步产物）
```

输出全部写入 `analysis/`（图件在 `analysis/fig/`）。

## 五、随机种子

所有随机化均由脚本内固定种子驱动，结果逐位可复现（逐位复现以稿件 Data Availability 与补充表 S4 列明的环境为准：Python 3.13.14、numpy 2.4.6、scipy 1.18.0、statsmodels 0.15.0，另需 pandas，未锁定版本；跨版本/环境可能存在浮点末位差异）：

- `p3c_montecarlo.py` 与 `p3c_pillar1_gw.py`：`SEED = 20261101`；
- `p3_inference.py` 与 `p3b_montecarlo.py`：`SEED = 20261031`（bootstrap 种子族，与上者配合使用）；
- `p2b_event_study.py` 无随机化步骤。

## 六、数据与引用说明

- `panel_merged.csv` 为公开出版物（水资源公报、统计年鉴）分省汇总数的整理结果，不含任何未公开的原始数据；
- 若在研究中使用本仓库数据或代码，请引用对应论文并注明原始数据来源（水利部《中国水资源公报》各年版；国家统计局《中国统计年鉴》各年版）。
