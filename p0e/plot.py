"""Reproduce the deadline curves from the audited summary."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from p0e.core import *
def draw(tab):
    colors={'short':'#687588','direct':'#bf5a23','tail':'#056d5d','fifo':'#374e6d',
            'repeat':'#09716a','random':'#a66c2a','live':'#8454ac'}
    names={'short':'Immediate answer','direct':'Continue','tail':'Continue + close',
           'fifo':'FIFO','repeat':'Skip repeats','live':'Skip + monitor','random':'Random skip'}
    marks={'short':'s','direct':'o','tail':'D','fifo':'s','repeat':'o','live':'^','random':'D'}
    plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,axs=plt.subplots(1,2,figsize=(11.7,4.95))
    fig.subplots_adjust(left=.073,right=.972,top=.72,bottom=.265,wspace=.18)
    ink='#173454'
    fig.text(.046,.912,'How many correct answers arrive before the deadline?',weight='bold',fontsize=17,color=ink)
    fig.text(.047,.839,f"P0-E     /     {tab['eligible']} unresolved prompts     /     Qwen3-8B     /     warm prefix cache     /     8 independent batches",fontsize=10.8,color='#536577')
    panels=[['direct','tail','short'],['fifo','repeat','live','random']]
    for i,(ax,methods) in enumerate(zip(axs,panels)):
        ax.set_title(['Unrestricted continuation','24 continuation slots per die'][i],loc='left',color=ink,pad=12,fontsize=12)
        for m in methods:
            ys=[tab['cells'][m if m=='short' else f'{m}-{t}']['correct'] for t in BUDGETS]
            ax.plot(BUDGETS,ys,marker=marks[m],ms=6,color=colors[m],lw=2,
                    ls='--' if m in ('short','random') else '-',label=names[m],zorder=3)
        ax.set_xticks(BUDGETS,[str(t)+' s' for t in BUDGETS])
        ax.set_xlim(13,67)
        ax.tick_params(length=0,pad=6,colors=ink)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
        ax.grid(axis='y',color='#dfe6ed')
        ax.set_ylabel('Correct answers',color=ink)
        ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.146),frameon=False,handlelength=2)
    fig.text(.044,.024,'Each panel uses its own y-axis. Costs exclude initial generation and cache warm-up. The immediate answer is reused at all deadlines.',fontsize=9,color='#536577')
    fig.savefig(E/'deadlines.png',dpi=175)
    plt.close(fig)
if __name__=='__main__':draw(get(E/'summary.json'))
