"""Create standalone research figures from the audited report data."""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from report_model import HERE, ROOT, BASE, META, RUNROOT, NEW_STATS, OLD_STATS

FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Times New Roman','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white'})


def pipeline():
    fig,ax=plt.subplots(figsize=(6.5,2.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,text,w=.18,h=.22):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.013',
                                   linewidth=.8,edgecolor='#52616b',facecolor='#f3f5f6'))
        ax.text(x,y,text,ha='center',va='center',fontsize=9)
    def arrow(x1,y1,x2,y2):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','lw':.9,'color':'#485b69'})
    box(.1,.52,'Ảnh\nđã che UI',.17,.25)
    box(.35,.79,'Global\n672 × 294')
    box(.35,.25,'Bốn crop\n336 × 336')
    box(.62,.79,'LoRA +\nglobal head',.2)
    box(.62,.25,'LoRA +\nlocal head',.2)
    box(.89,.79,'Chọn\nglobal Top-5',.18)
    box(.89,.25,'Rerank\ntrong Top-5',.18)
    arrow(.19,.57,.245,.75);arrow(.19,.47,.245,.29)
    arrow(.45,.79,.505,.79);arrow(.45,.25,.505,.25)
    arrow(.735,.79,.79,.79);arrow(.735,.25,.79,.25);arrow(.89,.65,.89,.39)
    ax.text(.5,.025,'Cùng encoder LoRA theo seed; λ chọn trên validation; tập Top-5 giữ nguyên.',
            ha='center',va='center',fontsize=8.5)
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.02)
    fig.savefig(FIG/'pipeline.png',dpi=260);fig.savefig(FIG/'pipeline.pdf');plt.close(fig)


def benchmark():
    names=['Pipeline của nhóm, supervised (3 seed)','StreetCLIP text zero-shot',
           'Qwen3-VL-4B, zero-shot','Qwen3-VL-8B, zero-shot','LLaVA-NeXT Mistral, zero-shot']
    values=[100*float(BASE['macro_f1_supported_mean'])]
    for path in ['streetclip_zeroshot_short_20261207_220538/test/metrics.json',
                 'geobench_vlm_20261121_143652/qwen4/metrics.json',
                 'geobench_vlm_20261121_143652/qwen8/metrics.json',
                 'geobench_vlm_20261121_143652/llava_mistral/metrics.json']:
        values.append(100*META[RUNROOT+path]['data']['macro_f1_supported'])
    fig,ax=plt.subplots(figsize=(6.5,2.7))
    yy=np.arange(len(names));ax.barh(yy,values,color=['#284e69']+['#8e9ca6']*4,height=.55)
    ax.set_yticks(yy,names,fontsize=9);ax.invert_yaxis();ax.set_xlim(0,74)
    ax.set_xlabel('Macro-F1 trên 111 nhãn có test (%)',fontsize=10)
    ax.xaxis.grid(True,color='#e3e7ea',linewidth=.6);ax.set_axisbelow(True)
    for y,v in zip(yy,values):ax.text(v+.8,y,f'{v:.2f}'.replace('.',','),va='center',fontsize=9)
    fig.subplots_adjust(left=.43,right=.98,bottom=.24,top=.98)
    fig.savefig(FIG/'benchmark.png',dpi=260);fig.savefig(FIG/'benchmark.pdf');plt.close(fig)


def intervals():
    entries=[('Full-train so baseline',NEW_STATS['comparisons']['full_train_vs_release']['metrics']['macro_f1_supported']),
             ('Full-train so K-Means',NEW_STATS['comparisons']['full_train_vs_kmeans']['metrics']['macro_f1_supported']),
             ('K-Means so baseline',OLD_STATS['metrics']['macro_f1_supported']),
             ('Cue, chỉ seed 406',NEW_STATS['comparisons']['cues_vs_release_seed406']['metrics']['macro_f1_supported'])]
    fig,ax=plt.subplots(figsize=(6.5,2.6))
    for i,(label,m) in enumerate(entries):
        value=m['observed_delta_pp'];lo,hi=m['conditional_group_bootstrap_95ci_pp']
        ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='o',capsize=4,color='#284e69',markersize=4)
    ax.set_yticks(range(len(entries)),[x[0] for x in entries],fontsize=9);ax.invert_yaxis()
    ax.axvline(0,color='#9a5d52',linestyle='--',linewidth=.8)
    ax.set_xlim(-.55,1.7);ax.set_xlabel('Chênh lệch Macro-F1 (điểm phần trăm)',fontsize=10)
    ax.xaxis.grid(True,color='#e3e7ea',linewidth=.6);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.31,right=.98,bottom=.25,top=.94)
    fig.savefig(FIG/'paired_intervals.png',dpi=260);fig.savefig(FIG/'paired_intervals.pdf');plt.close(fig)


pipeline();benchmark();intervals()
original=ROOT/'output/analysis/streetclip_gradcam_20261113_135500/06_20-99/gradcam_vs_occlusion.png'
assert original.exists()
shutil.copy2(original,FIG/'xai_example.png')
print(str(FIG))
