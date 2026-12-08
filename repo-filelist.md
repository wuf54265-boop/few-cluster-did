# repo/ 完整文件清单

| 相对路径 | 说明 |
|---|---|
| `README.md` | 仓库总说明：论文标题、数据来源与合并规则、文件结构、运行环境、复现步骤、随机种子、引用说明 |
| `code/p2b_event_study.py` | 第 1 步：数据合并校验、基准 DID、事件研究、平行趋势检验、描述统计（产出 panel_analysis.csv，供后续脚本使用） |
| `code/p3_inference.py` | 第 2 步：naive / WCB / RI 三种推断方法比较与事件研究推断（依赖 p2b） |
| `code/p3b_montecarlo.py` | 第 3 步：主蒙特卡洛（WCB/RI 的 size 与功效）（依赖 p2b） |
| `code/p3c_montecarlo.py` | 第 4 步：推断 size 的 m 网格蒙特卡洛，产出 mc_boundary.csv（附录表 A8 来源）（依赖 p2b） |
| `code/p3c_pillar1_gw.py` | 第 5 步：支柱一真 y_gw 版，产出 mc_infer_size_m_gw.csv（依赖 p2b、p3c） |
| `data/panel_merged.csv` | 主面板：31 省 × 2010—2023 = 434 行，供用水全部变量（公开公报/年鉴汇总数，可公开） |
| `data/tax_rates.csv` | 水资源税最低平均税额（10 省 × 生效年份），每行附来源文号（财税〔2016〕55号、财税〔2017〕80号等）与官方 URL |
| `data/口径对照.csv` | 公报值 vs 年鉴值逐指标对照（合并规则"重叠以公报为准"的核验记录） |
| `data/源说明.md` | 数据来源、抓取过程（含国家统计局数据发布库 403 的完整尝试记录）与合并规则说明 |
| `data/va_说明.md` | va.csv 数值列全空的原因：分省工业增加值口径不可得的主动选择（规上 ≠ 全部工业，禁止指数倒推） |
| `data/va.csv` | 分省工业增加值骨架（31 省 × 14 年，数值列全空，见 va_说明.md） |

**未入库**：`analysis/`（全部结果文件由上述脚本重新生成）、scripts/ 中其余数据抓取与 docx 构建脚本、任何含作者个人信息的文件。
