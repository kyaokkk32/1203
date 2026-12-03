"""Rebuild reports exclusively from completed per-image caches."""
from audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    summary=list(csv.DictReader((HERE/'historical_summary.csv').open()))
    rank=list(csv.DictReader((HERE/'ranker_selected.csv').open())) if (HERE/'ranker_selected.csv').exists() else []
    groups=defaultdict(list)
    for r in rank:groups[r['split'],r['match'],int(r['cap']),r['selector']].append(r)
    for (s,m,c,n),rs in groups.items():
        tp=sum(float(r['tp']) for r in rs);fp=sum(float(r['fp']) for r in rs);gt=sum(float(r['n_gt']) for r in rs)
        summary.append(dict(split=s,match=m,cap=c,selector=n,images=len(rs),gt=gt,recall=tp/gt,precision=tp/max(1,tp+fp),bytes=np.mean([float(r['bytes']) for r in rs]),psnr=np.mean([float(r['psnr']) for r in rs if r['psnr']]),service=np.mean([float(r['served']) for r in rs])))
    save('selection_summary.csv',summary)
    (HERE/'figures').mkdir(exist_ok=True)
    for split in ['val','test']:
        plt.figure(figsize=(7,4))
        for name in ['strong_global','diagnostic_recall','sender_psnr','linear_sender','confidence_rule']:
            a=sorted([r for r in summary if r['split']==split and r['match']=='matched' and r['selector']==name],key=lambda r:int(r['cap']))
            plt.plot([int(r['cap']) for r in a],[float(r['recall'])*100 for r in a],marker='o',label=name)
        plt.xlabel('Packet budget (per-image matched actual bytes)');plt.ylabel('Animal recall (%)');plt.legend(fontsize=8);plt.tight_layout();plt.savefig(HERE/'figures'/f'{split}_cached_recall.png');plt.close()
    smoke=list((HERE/'cache'/'smoke').glob('*.json'))
    status={'smoke_completed':len(smoke),'smoke_required':20,'val_new_paths':len(list((HERE/'cache'/'val').glob('*.json'))),'test_new_paths':len(list((HERE/'cache'/'test').glob('*.json'))),'historical_audit_complete':True,'external_complete':False,'formal_training_started':False}
    (HERE/'historical_audit_status.json').write_text(json.dumps(status,indent=2))
    lines=['# 自适应全局—局部码率分配实验','', '当前报告按已完成缓存生成。历史候选审计已完成，新路径与外部评估进度见 status.json。','', '## 数据与口径','', '200 张验证图，600 张重复使用的历史测试图，933 个人工动物框。全部候选统一 256px 编码与重建评价，MD V6 Compact 640 输入、阈值0.2、IoU0.5。400B/包，8B应用头，392B载荷。逐图 matched 上限取充分调参全局 ProgDTD 实际字节。图像和框保持在分母。','', '## 预算空余原因','', '旧候选生成器按旧记录成本和固定基础 z 试算，再优化共享 z 和紧凑格式。优化节省没有回流到动作生成。全局宏动作也沿用浅基础 z 估价。上一轮24包平均3534B来自有限路径的终止状态，不能归因于所有通道均不值得传输。旧缓存没有逐动作拒绝日志，因此不可行动作数量和终止深度留空，不虚构补齐。新路径逐步记录 denied、terminal、feasible 和剩余B。','', '## 有限候选精确离线选择','', 'historical_pareto.csv 逐图列出已测候选中 Recall/PSNR 非支配状态。diagnostic_recall 在预算可行的全部已测状态中精确最大化 TP，再最小化FP与字节，仅作诊断。sender_psnr 的像素失真由发送端原图计算，可部署但忽略发送端候选重建计算成本。候选含六权重历史全局、空间、混合及紧凑复用真实编码结果，限定256px。这个上限只覆盖已测有限候选集。','', '|划分|预算|强全局Recall|候选GT选择Recall|PSNR规则Recall|线性排序Recall|','|---|---:|---:|---:|---:|---:|']
    for split in ['val','test']:
        for cap in CAPS:
            def get(name):
                r=next((r for r in summary if r['split']==split and r['match']=='matched' and int(r['cap'])==cap and r['selector']==name),None)
                return f"{100*float(r['recall']):.2f}%" if r else '待评估'
            lines.append(f'|{split}|{cap}|{get("strong_global")}|{get("diagnostic_recall")}|{get("sender_psnr")}|{get("linear_sender")}|')
    lines+=['','## 新的真实累计码流','', 'allocation.py 将每个动作真实序列化为追加批次，共享z只定义一次。每步按当前整条实际长度报价，候选包含全局和局部，组大小4/8/16/32并允许4通道尾部。基础y/z=4/3，当前新增路径使用权重0；六权重强全局回退由历史真实基线候选提供。新增路径尚未覆盖全部权重。每个保存的接收状态调用独立解码器，对照编码端整数y逐符号校验；各预算取同一固定路径的前缀，无重传已有y。候选全局路径无重复z。examples保存完整真实码流、封包和可独立解码的累计前缀长度。','', '## 发送端排序','', '轻量线性模型使用PSNR、SSIM、实际字节、检测置信分数统计和候选族。置信分数来自缓存检测输出，匹配标签不进入特征。验证相机五折选择正则参数，再冻结后处理历史测试。当前缓存只提供分数，尚未实现原图与候选检测特征蒸馏差。排序器拟合使用验证GT，部署打分不使用GT。排序时间与候选生成、合成及检测时间应分别报告，历史缓存时间不能充当新系统总耗时。','', '## 外部数据核查','', '候选HBID24K在Scientific Data于2026-02-10发表，作者称24,318张图为人工框，来自摩洛哥、哈萨克斯坦和乌兹别克斯坦。Figshare条目28202888提供图像与JSON。当前尚未获取并核实相机ID与MD训练清单重叠。公开日期晚于模型发布只能降低风险，不能证明无私有训练重叠。下载错误保存在external_download_attempts.json。未将MD生成伪框视作人工GT。','', '来源 https://www.nature.com/articles/s41597-025-06496-2 与 https://megadetector.readthedocs.io/en/latest/userguide.html','', '## 训练决策与限制','', '外部复现和对强全局稳定改进尚未成立，暂不正式网络训练。缓存候选诊断与轻量排序已执行。历史测试重复使用，WCS漏标及MegaDetector训练重叠风险保留，外部测试不得调参。新路径完整200图验证、600图探索以及外部评估未完成时，本报告不作最终性能结论。']
    (HERE/'HISTORICAL_CANDIDATE_AUDIT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
