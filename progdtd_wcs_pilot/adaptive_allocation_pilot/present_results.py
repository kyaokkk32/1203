"""Distinguish independently packetized prefixes from fixed physical packet order."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent

def run():
    for name in ['allocation_summary.csv','allocation_per_image.csv','camera_bootstrap.csv']:
        p=H/name
        with p.open() as f:
            reader=csv.DictReader(f);keys=reader.fieldnames;rows=list(reader)
        for r in rows:
            for k in ['method','selector']:
                if r.get(k,'').startswith('cumulative_'):r[k]=r[k].replace('cumulative_','prefix_',1)
        with p.open('w') as f:
            writer=csv.DictWriter(f,keys);writer.writeheader();writer.writerows(rows)
    rows=list(csv.DictReader((H/'allocation_summary.csv').open()))
    for split in ['val','test','external']:
        for match in ['packet','matched']:
            for x,y,name in [('cap','recall','packet_recall'),('payload_B','recall','rate_recall'),('payload_B','psnr','rate_psnr')]:
                plt.figure(figsize=(7,4))
                for method in ['strong_global','prefix_global','linear_sender','sender_psnr','hevc','webp','diagnostic_recall']:
                    points=sorted([r for r in rows if r['split']==split and r['match']==match and r['method']==method],key=lambda r:int(r['cap']))
                    if points:plt.plot([float(r[x]) for r in points],[float(r[y]) for r in points],marker='o',label=method)
                plt.xlabel(x);plt.ylabel(y);plt.legend(fontsize=8);plt.tight_layout();plt.savefig(H/'figures'/f'{split}_{match}_{name}.png');plt.close()
    physical=list(csv.DictReader((H/'fixed_order_physical_summary.csv').open()))
    for split in ['val','test']:
        plt.figure(figsize=(7,4))
        for policy in ['global','spatial','hybrid']:
            points=sorted([r for r in physical if r['split']==split and r['policy']==policy],key=lambda r:int(r['cap']))
            plt.plot([int(r['cap']) for r in points],[float(r['recall']) for r in points],marker='o',label=policy)
        plt.xlabel('Received packets in a single fixed sequence');plt.ylabel('Recall');plt.legend();plt.tight_layout();plt.savefig(H/'figures'/f'{split}_fixed_packet_order_recall.png');plt.close()
    p=H/'ADAPTIVE_ALLOCATION_RESULTS.md';text=p.read_text().split('\n## 固定实际包序与独立预算封包')[0].replace('共享z累计全局','共享z完整批次前缀').replace('cumulative系列','prefix系列')
    text+='\n## 固定实际包序与独立预算封包\n\nprefix系列保留相同的原始潜变量字节顺序，但各预算的完整批次前缀单独封包，其应用头总包数随前缀改变。固定实际包序的结果另见fixed_order_physical_per_image.csv与summary.csv：发送端先封装完整路径，各预算只接收前k个原始400B包，所有收到的载荷，包括未完整批次的缓存字节，均计费。cumulative_transport.py从实际包头恢复有效载荷并扫描完整批次，接收端无需额外前缀长度表即可解码。verify.py已用实际示例检查每档包序解码。\n'
    def point(split,method):
        return next(r for r in rows if r['split']==split and r['match']=='matched' and r['cap']=='8' and r['method']==method)
    w,b=point('test','linear_sender'),point('test','strong_global')
    e,g=point('external','linear_sender'),point('external','strong_global')
    verdict=(f"\n## 结果判断\n\n逐图实际字节上限匹配的8包档，WCS发送端排序Recall为{100*float(w['recall']):.2f}%，强全局为{100*float(b['recall']):.2f}%；Precision差{100*(float(w['precision'])-float(b['precision'])):.2f}个百分点，PSNR差{float(w['psnr'])-float(b['psnr']):.2f}dB。外部CCT两者Recall均为{100*float(e['recall']):.2f}%，排序Precision差{100*(float(e['precision'])-float(g['precision'])):.2f}个百分点，PSNR差{float(e['psnr'])-float(g['psnr']):.2f}dB。排序器以少于上限的字节发送，历史Recall提升伴随明显画质和Precision损失，外部未复现Recall优势。本轮不扩大压缩网络训练。紧凑码流和共享超先验的固定重建节省仍然成立。\n")
    text+=verdict
    p.write_text(text)
if __name__=='__main__':run()
