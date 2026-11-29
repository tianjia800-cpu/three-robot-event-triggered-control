"""Plot cumulative team events and the comparable decision counts for both samples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD, NEW, INK = "#5B7086", "#00786D", "#203645"


def draw(results, show=False):
    names = {font.name for font in font_manager.fontManager.ttflist}
    preferences = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "SimHei")
    font = next((name for name in preferences if name in names), None)
    if font is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC to render these labels.")
    plt.rcParams.update({"font.family":[font, "DejaVu Sans"], "axes.unicode_minus":False,
                         "font.size":10,"axes.labelcolor":INK,"text.color":INK,
                         "axes.edgecolor":"#AEBBBE","xtick.color":"#53646C","ytick.color":"#435965"})
    cfg = json.loads((results/"config.json").read_text(encoding="utf8"))
    summary = json.loads((results/"summary.json").read_text(encoding="utf8"))
    with (results/"paired.csv").open(encoding="utf-8-sig",newline="") as fp:
        paired = list(csv.DictReader(fp))

    fig, axes = plt.subplots(2,2,figsize=(10.9,7.4),gridspec_kw={"height_ratios":[1.5,1.0]})
    fig.subplots_adjust(left=.14,right=.97,top=.81,bottom=.095,wspace=.40,hspace=.46)
    fig.text(.045,.959,"车队事件触发频率",fontsize=20,fontweight="bold",va="center")
    fig.text(.045,.907,"每批 15 次配对试验，每次 1,000 个车队决策步。切换历史速度也计一次触发。",fontsize=10.8)
    for col,(sample,title) in enumerate((("original","原 15 组配对试验"),("fresh","新增 15 组配对试验"))):
        timeline, counts = axes[:,col]
        entry = [cfg["dt_s"]*int(r["matched_prefix_steps"]) for r in paired if r["sample"]==sample]
        timeline.axvspan(min(entry),max(entry),color="#DDE5E4",alpha=.55,lw=0)
        for method,color,name in (("C",OLD,"原规则 C"),("D",NEW,"新规则 D")):
            with np.load(results/sample/(method+".npz")) as data:
                status = data["team_status"]
                mask = ((status>=1)&(status<=4))|(status==6)
            curve = np.r_[0,mask.sum(axis=(1,2)).cumsum()/summary[sample][method]["trials"]]
            t = np.arange(len(curve))*cfg["dt_s"]
            timeline.plot(t,curve,color=color,label=name,lw=2.2)
            timeline.text(t[-1]-.7,curve[-1]+30,f"{curve[-1]:.0f} 次",color=color,
                          ha="right",va="bottom",fontsize=9.8)
        timeline.set_title(title,loc="left",fontsize=13,fontweight="bold",pad=9)
        timeline.set(xlim=(0,50),ylim=(0,1060),xlabel="时间（s）",ylabel="平均每次试验的累计触发数")
        timeline.set_yticks(np.arange(0,1001,250))
        timeline.grid(color="#DBE3E4",lw=.65)
        timeline.set_axisbelow(True)
        timeline.spines[["top","right"]].set_visible(False)
        positions = np.arange(4)
        metrics = ("request","qp","numerical","changed")
        labels = ["车队触发","联合修正","数值 QP","实际改变线速度"]
        for method,color,off in (("C",OLD,-.18),("D",NEW,.18)):
            stat = summary[sample][method]
            values = np.array([100*stat[k]/stat["steps"] for k in metrics])
            counts.barh(positions+off,values,height=.29,color=color)
            for y,v in zip(positions+off,values):
                counts.text(v+1.1,y,f"{v:.1f}%",va="center",color=color,fontsize=8.7)
        counts.set(yticks=positions,yticklabels=labels,xlim=(0,114),xticks=[0,25,50,75,100],
                   xlabel="占本组 15,000 个车队步的比例（%）")
        counts.invert_yaxis()
        counts.grid(axis="x",color="#DFE6E7",lw=.62)
        counts.set_axisbelow(True)
        counts.spines[["top","right","left"]].set_visible(False)
        counts.tick_params(axis="y",length=0)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.035,.896),ncol=2,frameon=False)
    fig.text(.045,.027,"灰色时间带表示各次试验首次估计三车均入区的时刻范围。数值 QP 按调用数值求解器的车队步计。",
             fontsize=9.1,color="#53646C")
    fig.savefig(results/"trigger_comparison.png",dpi=195,facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,nargs="?",default=ROOT/"results")
    parser.add_argument("--no-window",action="store_true")
    args=parser.parse_args()
    draw(args.results,show=not args.no_window)
