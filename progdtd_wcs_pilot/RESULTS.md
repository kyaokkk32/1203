# ProgDTD 抗漏检区域编码：WCS 预实验（2026-12-02）

## 结论

本次设置下，**暂不支持把“四象限抗漏检编码”作为小论文的核心创新点**。在测试集 600 张图、933 个真实动物框上，发送端 MegaDetector V6 Compact 原图检测在阈值 0.2 的目标级漏检率为 **23.26%（217/933）**；降低阈值和 SAHI 都不能消除漏检。但在真实 ProgDTD 码流、400B 报文约束下，区域分配的离线上限相对简单策略，在进一步检查的相同 **14 包总容量**时也只高 **2.68 个百分点**召回率（95% 区间 **[1.60, 3.95]**），低于预设的 10 个百分点门槛。现有码率点对原来已检出的目标损害很大。

这只是可行性预实验，不是独立泛化结论。官方资料明确写明 **WCS 被用于 MegaDetector v4，后续 v5 继承了这些训练数据**；本次使用的 **V6 Compact** 的逐图训练清单未获得，不能确认或排除它与所选 WCS 图片重叠。官方相机位置划分不能替代这一核查。已目视核查测试集 60 张无框图，至少两张可见动物却没有框；正例框完整性仍未逐图复核。详见 `ANNOTATION_AUDIT.md`。“漏检”是相对发布版标注的测量值。

## 数据、隔离和评价

- WCS bbox 发布版与官方 `wcs_splits.json`；确定性种子 1202，按官方位置拆分：训练 200、验证 200、测试 600；1000 张图片全部存在，图片 ID 唯一，测试覆盖 155 个相机位置。兼顾空图、多目标、小目标、按拍摄时钟推断的夜间及普通图。空图纳入精确率评价。
- 真值为 WCS 原始人工框，不使用检测器伪标签。动物类、IoU ≥ 0.5 的贪心一对一匹配。阈值 0.1、0.2、0.3、0.5。AP50 是保存的最低置信度 0.05 以上预测在相应阈值截断后的 AP，**不等同完整置信度范围的 COCO AP**。
- SAHI：MD V6 Compact，640×640 分块、20% 重叠、仅分块预测；耗时含切块和合并。原图检测与 SAHI 均使用原始像素坐标。小目标按标注框占原图面积 ≤1% 定义；“夜间”仅按拍摄时钟，不能保证真实光照。

## 实验 1：真实漏检

| 测试集 600 张，933 框 | 阈值 | TP / FP / FN | Precision | Recall | 中位推理秒/图 |
|---|---:|---:|---:|---:|---:|
| MD V6 Compact 原图 | 0.1 | 756 / 244 / 177 | 75.60% | 81.03% | 见汇总 CSV |
| MD V6 Compact 原图 | 0.2 | 716 / 142 / 217 | 83.45% | 76.74% | 0.058 |
| MD V6 Compact 原图 | 0.3 | 679 / 96 / 254 | 87.61% | 72.78% | 见汇总 CSV |
| MD V6 Compact 原图 | 0.5 | 598 / 44 / 335 | 93.15% | 64.09% | 见汇总 CSV |
| MD V5a 官方预计算预测 | 0.2 | 825 / 123 / 108 | 87.03% | 88.42% | 未提供 |
| 低分辨率再放大 | 0.2 | 361 / 84 / 572 | 81.12% | 38.69% | 0.032 |
| 640 像素、4% 潜变量粗层 | 0.2 | 119 / 455 / 814 | 20.73% | 12.75% | 0.019 |
| SAHI 原图 | 0.2 | 630 / 1260 / 303 | 33.33% | 67.52% | 0.294 |

原图阈值 0.2 的漏检率 23.26%；相机位置 bootstrap 95% 区间 **[19.60%, 26.85%]**。降至 0.1 后仍漏 177 个目标，FP 从 142 增至 244。SAHI 找回原图漏掉的 37/217 个目标，但也失去 123 个原图已检出的目标，整体召回率降低 9.22 个百分点，配对 bootstrap 区间 **[-12.11, -6.15]**。SAHI 对原图漏检目标的补获率为 17.05%，区间 **[13.06%, 21.10%]**。

补充了 [LILA 发布的 MD V5a 预计算预测](https://lila.science/megadetector-results-for-camera-trap-datasets/)，**1000/1000** 张样本均有对应结果。阈值 0.2 时，测试集 V5a 召回 **88.42%**，比本次自行推理的 V6 Compact 高 **11.68 个百分点**，按正例相机位置配对 bootstrap 区间 **[9.19, 14.19]**；有 **128 个目标仅 V5a 检出，19 个仅 V6 Compact 检出**。V5a 的 0.1、0.3、0.5 阈值召回分别为 **90.78%、86.50%、82.10%**。这说明发送端漏检对模型选择很敏感，简单更换检测器可能比区域编码更有效。但 V5a 结果由 LILA 于 2022 年预计算，**不是本次自行运行**，没有可比的推理耗时；而且 V5 训练数据明确包含 WCS，不能将其较高成绩解释为新场景泛化更强。原始来源、逐图转换及配对表见 `results/mdv5a_official_source.json`、`results/model_target_comparison.csv`。

阈值 0.2 时，小目标原图召回 **216/327 = 66.06%**，多目标场景目标召回 **394/543 = 72.56%**；普通组为 **106/120 = 88.33%**。预测框并集占原图面积的逐图均值：原图 **8.96%**、低分辨率 **18.55%**、640 像素粗层 **77.00%**、SAHI **13.48%**。CSV 另留框面积求和截到 1 的旧指标，那个指标不能代替并集面积。640 像素粗层是未熵编码的潜变量截断重建，仅用于检验检测衰减，不能视为报文字节实验。

## 实验 2：真实熵编码和区域预算

复用旧实验 `roi/pilot.py` 的 `pack`、`record`，原项目和旧实验没有修改。ProgDTD 整图粗层保留 4% 通道，四个独立象限增强记录各保留 55%，逐图枚举 16 种状态。实际 z/y 熵码流、记录头、8B 帧头均计入字节；`pack` 当场对熵码流解码，并校验量化值。400B 报文扣除 8B 应用包头后每包载荷 392B；以发送粗层所需包数为基础，再增加 0/1/2/3/4/6/8 包。记录可在相邻包中连续装载，所以使用 `ceil(总字节/392)`。所有策略使用同一接收端 MD V6 Compact、阈值 0.2、IoU 0.5。

640 像素试跑的 20 张图，粗层码流中位 **4706B**，远超基础短报文。改到最长边 256 像素后，粗层均值约 **800B**，可以研究 0–8 个附加包；这也造成明显检测性能瓶颈。256 像素的 600 张测试和 200 张验证均已完成。

| +8 个附加包，测试集 | 动物 Recall | Precision | 原图漏检目标恢复率 | 原图已检目标保持率 | 平均真实字节 | 平均 PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 整图 ProgDTD，多码率点择可用最高 | 15.86% | 46.98% | 6.45% | 18.72% | 2733B | 27.94 dB |
| 均匀象限增强 | 13.08% | 45.86% | 5.53% | 15.36% | 3338B | 26.80 dB |
| 硬 ROI 优先 | 13.50% | 29.37% | 5.07% | 16.06% | 2219B | 25.10 dB |
| 低阈值 ROI | 14.68% | 31.35% | 6.45% | 17.18% | 2346B | 25.31 dB |
| ROI 扩张 | 15.01% | 33.57% | 5.53% | 17.88% | 2487B | 25.51 dB |
| 软置信度排序 | 14.68% | 31.93% | 5.99% | 17.32% | 2397B | 25.38 dB |
| 离线最优（真值仅作上限） | 16.83% | 29.07% | 5.53% | 20.25% | 1123B | 23.88 dB |

离线最优先最大化原图漏检目标恢复，再最大化原图已检目标保持；由于有些增强会破坏检测，最优方案可能不花完预算，所以平均字节和 PSNR 比简单策略低。不能把它当作实际可部署算法。+8 包时比验证集选出的 ROI 扩张高 **1.82 个百分点**召回；与整图多码率基线相比只高 **0.96 个百分点**。固定背景份额在验证集对 0、25%、50%、75%、100% 搜索，所有预算均选 0，+8 包测试召回 15.01%，未提供增益。`region_analysis_*_summary.csv` 中的 `all_tiles` 指“四块全发或只发粗层”，并非整图 ProgDTD；整图结果在 `full_analysis_test_summary.csv`。

固定低阈值排序的累计传输与独立预算最优分开记录，+8 包召回 **14.68%**。独立四象限增强记录不是 ProgDTD 原码流的续传。人工删去一个原本正确的发送端检测框后，共 468 张图可做该控制；+8 包离线上限恢复被删目标 **6.41%**，软置信度策略 **5.77%**，说明目前失效的主要瓶颈在低码率重建/检测，而不是排序策略。

### 继续核查：384 像素和相同总包数

对 384 像素也完成了 20 张试跑、200 张验证、600 张测试和整图对照。其粗层码流中位约 **1864B**，通常比 256 像素的粗层多约 3 包。若仍写“粗层 +8 包”，两种分辨率的**总容量不同**，不能据此直接断言高分辨率更好。因此又按每张图相同的总包数上限重新枚举可发码流；无法装入粗层的图计为未服务，全部 600 张图仍留在召回率分母中。

| 总容量上限 | 256 像素整图 | 384 像素整图 | 384 像素低阈值 ROI | 384 像素离线上限 |
|---:|---:|---:|---:|---:|
| 11 包 | 15.86% | 15.01% | 14.26% | 15.97% |
| 12 包 | 18.86% | 16.40% | 16.83% | 18.65% |
| 14 包 | 19.51% | 20.47% | 20.58% | 23.26% |

11 包时 256 像素整图比 384 像素整图高 0.86 个百分点，但配对 bootstrap 区间 **[-2.36, 4.30]**，没有可靠差异。14 包时 384 像素离线上限比其低阈值 ROI 高 **2.68 个百分点**，区间 **[1.60, 3.95]**；比整图高 2.79 个百分点，区间 **[0.55, 5.24]**。即使增加到 14 包，召回率也仅约 20%–23%，未解决重建后大量漏检的问题。图见 `results/fixed_total_packets.png`，逐图结果和配对区间分别见 `results/fixed_total_budget_test.csv`、`results/fixed_total_bootstrap.csv`。

区域编码 5 条记录的编解码合计耗时中位 **0.105 秒/图**；16 种状态的检测合计中位 **0.233 秒/图**。这两个耗时含批量处理，不能外推为单次接收端实时延迟。逐图耗时、PSNR、码流字节、AP50、报文数均已保存为 CSV/JSONL。

## 判断与限制

预设门槛是低报文预算下离线最优稳定领先最强简单策略 10 个百分点以上，并且不明显损害已有目标。256 和 384 像素结果都远未达到，故**不扩展 4×4，也不训练任务收益排序器，不改 ProgDTD 网络**。当前压缩重建对已有目标的损害比区域排序更紧迫。下一步若继续研究，应先找到在实际短报文预算内能保持基本动物可检性的整图码率/分辨率组合，再重新评估区域策略。

尚未在服务器**自行运行** MegaDetector V5 与 V6 Extra：官方权重已下载到本地 `models/`，但服务器到权重源连接超时，VPN 上传 200–280MB 权重过慢；V5 仅有 LILA 的官方预计算预测，V6 Extra 没有测试。正例逐图标注完整性复核未完成，无框图中也已有至少两例漏标。V6 Compact 的 WCS 训练重叠风险尚未排除，“真实漏检率”只适用于此基准组合；投稿前需换一个可证明未参与检测器训练的外部数据集再验证。

## 复跑与产物

- 远端目录：`/mnt/proj/progdtd_wcs_pilot`；本地镜像：`E:\satellite\progdtd_wcs_pilot`。源数据清单 `manifest.json`，官方标注和划分在 `metadata/`，1000 张按需图片在 `images/`。
- 脚本执行顺序：`fetch_metadata.py --v5`（校验官方文件 SHA256）→ `prepare_wcs.py prepare` → `prepare_wcs.py smoke` / `download` → `smoke.py` → `evaluate_detection.py`；`sahi_baseline.py` → `target_analysis.py`、`bootstrap_detection.py`；`import_v5_official.py` → `evaluate_detection.py` → `compare_models.py`；`region_states.py --smoke --max-side 256` → `--split val --n 200` → `--split test --n 600` → `analyze_regions.py`、`bootstrap_regions.py`、`tune_background.py`、`progressive_analysis.py`；再以 `--max-side 384` 重复区域编码与分析；`full_states.py` → `analyze_full.py`（分别测试 256/384）→ `fixed_total_budget.py`、`bootstrap_fixed_total.py`；`plot_results.py`、`audit_empty.py`。均用 `/mnt/proj/progdtd_wcs_pilot/.venv/bin/python`。`prepare_wcs.py` 的下载步骤会跳过已有图片并替换失效 URL。
- 图：`results/detection_thresholds.png`、`results/packet_recall.png`、`results/fixed_total_packets.png`。逐图表：`results/mdv6c_all.csv`、`results/mdv5a_official.csv`、`results/model_target_comparison.csv`、`results/sahi_test.csv`、`results/target_test.csv`、`results/region_analysis_test_256.csv`、`results/region_analysis_test_384.csv`、`results/full_analysis_test.csv`、`results/full_analysis_test_384.csv`、`results/fixed_total_budget_test.csv`。置信区间：`results/detection_bootstrap.csv`、`results/model_bootstrap.csv`、`results/region_bootstrap.csv`、`results/region_bootstrap_384.csv`、`results/fixed_total_bootstrap.csv`。真实示例码流：`results/example_record_0.bin` 至 `_4.bin`，重建图 `results/example_base.png`、`results/example_all_tiles.png`。空图目视核查：`ANNOTATION_AUDIT.md`、`results/audit_empty_*.jpg`。
- 数据出处：[WCS 发布页](https://lila.science/datasets/wcscameratraps)、[MegaDetector 与 LILA 数据关系](https://lila.science/megadetector-results-for-camera-trap-datasets/)、[MegaDetector 模型说明](https://github.com/agentmorris/MegaDetector/blob/main/megadetector.md)。
