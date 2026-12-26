"""Optional figure for the P0-C train-set report, using only the archived summary."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from p0c.core import get,R

def draw():
    sub=get(R/'summary.json')['fresh']
    budgets=list(sub['budget'])
    colors=['#096f71','#cc591c','#52469d']
    fig,axs=plt.subplots(1,3,figsize=(12,4.35))
    fig.subplots_adjust(top=.70,left=.06,right=.98,bottom=.23,wspace=.25)
    fig.text(.05,.91,f"Truncation recovery on {sub['n']} new Level 5 questions",weight='bold',fontsize=16,color='#132d44')
    for ax,metric,title in zip(axs,['correct','parsed','used'],['Correct answers','Parsed answers','Mean tokens charged']):
        for label,arm,color,marker in zip(['Continue','Restart','Force finish'],['continue','restart','finish'],colors,['o','s','^']):
            cells=[sub['budget'][b]['arms'][arm] for b in budgets]
            ys=[v[metric]/(v['n'] if metric=='used' else 1) for v in cells]
            ax.plot(range(4),ys,marker=marker,linewidth=2.2,markersize=6,label=label,color=color)
        ax.set_xticks(range(4),budgets)
        ax.set_ylim(bottom=0)
        ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#132d44',pad=9)
        ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.grid(axis='y',color='#dae3ed',linewidth=.8)
        ax.set_axisbelow(True)
        for edge in ax.spines.values():edge.set_visible(False)
        ax.tick_params(length=0,pad=5,colors='#3c5264')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='center left',bbox_to_anchor=(.044,.825),ncol=3,frameon=False)
    fig.text(.52,.103,'Additional token cap per question',ha='center',fontsize=11)
    fig.text(.52,.035,'Shorter caps replay the same outputs. Charges include the 22-token cue where used and exclude prompt replay.',ha='center',fontsize=9,color='#3c5264')
    fig.savefig(R/'recovery.png',dpi=165)
    plt.close(fig)
if __name__=='__main__':draw()
