# ProgDTD 野生动物短报文压缩实验

本仓库汇集 WCS 野生动物图像在真实短报文约束下的学习压缩实验，包含代码、冻结配置、逐图结果、统计表、曲线、重建示例、真实熵编码码流和运行日志。报告以中文为主。

每包 400 B，应用包头 8 B，有效载荷 392 B。研究从分辨率和压缩失真分解，推进到潜变量空间—通道增强、共享超先验、紧凑序列化和发送端自适应分配。

## 从哪里开始

| 顺序 | 实验目录 | 报告与主要问题 |
|---|---|---|
| 0 | [`progdtd_wcs_pilot`](progdtd_wcs_pilot) | [早期总报告](progdtd_wcs_pilot/RESULTS.md)，全图、独立区域、固定总预算及检测器对照 |
| 1 | [`bottleneck_20261203`](progdtd_wcs_pilot/bottleneck_20261203) | [瓶颈与抗漏检](progdtd_wcs_pilot/bottleneck_20261203/BOTTLENECK_RESULTS.md)，缩放损失、压缩损失、ROI与框外探索 |
| 2 | [`spatial_channel_pilot_20261203`](progdtd_wcs_pilot/spatial_channel_pilot_20261203) | [潜变量空间—通道](progdtd_wcs_pilot/spatial_channel_pilot_20261203/SPATIAL_CHANNEL_RESULTS.md)，六权重核查、Kodak、真实rANS、JPEG/WebP/H.265 |
| 3 | [`hybrid_spatial_channel_pilot`](progdtd_wcs_pilot/hybrid_spatial_channel_pilot) | [全局与局部混合](progdtd_wcs_pilot/hybrid_spatial_channel_pilot/HYBRID_RESULTS.md)，真实动作成本及局部z消融 |
| 4 | [`adaptive_local_hyperprior_pilot`](progdtd_wcs_pilot/adaptive_local_hyperprior_pilot) | [共享z与紧凑码流](progdtd_wcs_pilot/adaptive_local_hyperprior_pilot/LOCAL_HYPERPRIOR_RESULTS.md)，固定重建、真实整包节省及任务收益 |
| 5 | [`adaptive_allocation_pilot`](progdtd_wcs_pilot/adaptive_allocation_pilot) | [自适应分配](progdtd_wcs_pilot/adaptive_allocation_pilot/ADAPTIVE_ALLOCATION_RESULTS.md)，强全局回退、候选Pareto、轻量排序和外部评估。已完成20图检查、200图验证、600图历史测试和87图外部CCT评估。以[状态文件](progdtd_wcs_pilot/adaptive_allocation_pilot/status.json)及[发布快照](SNAPSHOT_STATUS.md)判定完成情况 |

各轮常用文件为 `run.sh`、`config.json` 或相应专用配置、冻结选择JSON、报告Markdown、CSV、`figures/`、`examples/`、`cache/` 和 `logs/`。早期结果位于 `progdtd_wcs_pilot/results/`。`ARTIFACT_MANIFEST.csv` 记录发布文件的大小及SHA-256，可用于核对快照。

## 已得到的结果与适用范围

- 第一轮同检测链路下，256px未压缩缩放图Recall为67.85%，当时权重的全前缀重建为25.40%。压缩阶段造成了较大的检出损失。
- 固定24包时，ROI优先恢复原图漏检框24/217，即11.06%；框外探索为16/217，即7.37%。二者配对差为−3.69个百分点，95% CI为−6.56至−0.63。当前固定网格探索的预算效率不足。
- 充分调参的256px ProgDTD在6、8包档的Recall分别为10.93%、15.54%，对应H.265为8.57%、12.86%。不同预算的最优配置可以不同。
- 相同解码潜变量下，紧凑记录与共享z相对旧混合码流节省21.65%载荷，计入包头与填充节省16.97%实际传输字节。具体比较对象及区间见第四轮报告。
- 上一轮24包余量需要结合通道上限解释。旧混合配置在600/600张测试图已达到平均192个y通道。高预算需要更高质量权重或分辨率，最新逐图核查位于 `adaptive_allocation_pilot/historical_terminal_depth.csv`。

前几轮报告记录了各自当时的基线和参数，跨轮数字应按预算、重建尺寸、权重和实际字节口径核对。原图裁剪后独立重编码与整图潜变量增量编码分别记录。掩码诊断、GT贪心、已测有限候选精确选择均有对应标记。只有实际序列化并成功解码的结果进入正式码流统计。

## 更早的前置试验

[`progdtd_pilots_20261201`](progdtd_pilots_20261201) 保存服务器已有的超先验、ROI及正确性检查代码和派生结果，未将其作为本轮WCS正式证据重新审计。该目录的原始JPEG筛选图和预训练权重已排除。

最新自适应排序在逐图实际字节上限下，8包WCS Recall从15.54%升至22.19%，但Precision与PSNR下降。外部CCT Recall持平于27.47%，同时Precision与PSNR下降，因此本轮停止扩大压缩网络训练。正式统计见该轮`allocation_summary.csv`与`camera_bootstrap.csv`。

## 数据与评价

WCS采用官方相机划分，20张流程检查、200张验证、600张历史测试。测试包含155个相机位置、933个发布版人工框；933是跨图标注框总数，同一个体可能重复出现。接收端采用MegaDetector V6 Compact、640输入、置信度0.2、匹配IoU0.5。基础层装不下的图片仍保留在召回分母。Bootstrap以相机位置为簇配对抽样。

自然漏检指原图检测参考未匹配到的人工框；压缩漏检指原图已检、压缩后丢失的框。两者使用各自分母。WCS有漏标风险，MegaDetector训练来源也可能重叠。600张历史测试已跨轮复用，结果属于探索性证据。

最新外部候选包括CCT和HBID24K。CCT有人工框和官方相机划分，也被公开列为MegaDetector训练来源，具体训练位置未披露。HBID24K样本的相机ID可用性尚待核查。请以最新实验报告中的实际完成状态为准。

## 仓库内容与外部依赖

本仓库包含实验产生的缓存、逐图统计、曲线、重建及标注可视化、码流。原始数据集图片、完整上游标注包、外部数据下载目录、虚拟环境、模型权重和本地FFmpeg二进制由复现者另行准备。未改动的ProgDTD上游代码也从官方仓库获取。

- ProgDTD官方代码与六个预训练权重见 [ds-kiel/ProgDTD](https://github.com/ds-kiel/ProgDTD)。
- WCS及CCT的数据获取说明见 [LILA BC](https://lila.science/datasets)。
- MegaDetector见 [官方项目](https://github.com/agentmorris/MegaDetector)。
- H.265独立帧基线需要带libx265的FFmpeg。Pillow用于JPEG/WebP，CompressAI提供真实rANS接口。

`split_index.json`保留实验图像ID和相机划分索引。原人工框需从官方标注重新导入，之后按原始准备脚本生成本地manifest。查看已经发布的Markdown、CSV和图片不需要安装这些依赖。

## 复现

代码保留服务器原目录布局，以便核对原实验。默认根目录为 `/mnt/proj/progdtd_wcs_pilot`，上游模型代码为 `/mnt/proj/progdtd`，Python为前者的 `.venv/bin/python`。在新机器复现时，先配置对应路径或修改配置里的绝对路径，然后准备数据、权重与虚拟环境。各轮复用前轮模块和缓存，应保留本仓库的相邻目录结构。

```bash
cd /mnt/proj/progdtd_wcs_pilot/adaptive_local_hyperprior_pilot
./run.sh verify
./run.sh report
```

可运行 `python verify_artifacts.py` 核对发布清单。大型逐图CSV可下载后查看，报告与summary文件适合直接在GitHub阅读。

最新分配实验完整入口为 `./run.sh all`，仅重新汇总为 `./run.sh report`，校验为 `./run.sh verify`。各阶段入口为 `run.sh smoke`、`run.sh val`、`run.sh test`，可用 `--offset`、`--limit`分片及断点续跑。排序冻结由`expanded_pool.py freeze`执行；外部评估由`external_eval.py`执行；最终汇总由`final_report.py`执行。外部测试只在WCS验证冻结后运行。

## 失败记录与共享说明

`bottleneck_20261203/invalid_gpu_entropy/` 是明确失效的早期GPU熵编码诊断归档，保留用于溯源，不应混入有效结果。最新分配目录的`invalid_oracle_candidate_pool/`、`cache/external_invalid_oracle_fitted_ranker/`、`cache/external_legacy_import_scope/`和含`legacy_import_scope`的文件属于作废或修正前归档。正式候选入口已剔除GT生成的Oracle候选，排序器只用200张验证图重新冻结，外部结果全部重跑。修正前的本轮排序中间数字应作废。日志还保留已修复错误，正式结果以`ADAPTIVE_ALLOCATION_RESULTS.md`、`allocation_summary.csv`、`camera_bootstrap.csv`和`verification.json`为准。

代码分享旨在支持核查和复现。本仓库不另行授予上游数据、模型或依赖的许可，使用时请遵守各自发布条款并引用对应论文。
