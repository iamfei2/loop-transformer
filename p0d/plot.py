"""Optional figure from the audit tables; no engine or network."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from p0d.common import R,get

def draw():
    s=get(R/'summary.json')
    extra=get(R/'exploratory.json')['short_control']
    n=s['eligible']
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    fig.subplots_adjust(left=.18,right=.96,top=.72,bottom=.19,wspace=.12)
    ink='#142f46';colors=['#175a85','#14a687']
    fig.text(.04,.91,'Which answers make it before the deadline?',fontsize=17,color=ink,weight='bold')
    fig.text(.04,.842,f'Qwen3-8B   /   P0-D discovery set (includes inline answers)   /   {n} unresolved questions   /   64 s per batch',fontsize=10.5,color='#445768')
    modes=['direct','rewind','tail','early','short']
    names=['Continue','Return to cutoff','Finish at tail','Keep a backup','Backup alone*']
    maxv=max([z['triggered']['correct'] for z in s['cells'].values()]+[extra[m]['correct'] for m in ('hot','cold')])
    for j,(ax,state) in enumerate(zip(axes,('hot','cold'))):
        for i,method in enumerate(modes):
            if method=='short':
                vals=(0,extra[state]['correct'])
            else:
                rec=s['cells'][state+'-'+method]
                vals=tuple(rec['by_branch'][k] for k in ('natural','short'))
                assert sum(vals)==rec['triggered']['correct']
            total=sum(vals)
            for h,val in enumerate(vals):
                left=sum(vals[:h])
                if val:
                    ax.barh(4-i,val,left=left,height=.6,color=colors[h],zorder=2)
                    if val>=.11*maxv and all(vals):
                        ax.text(left+val/2,4-i,str(val),ha='center',va='center',color='white',fontsize=9,weight='bold')
            ax.text(total+.022*maxv,4-i,str(total),ha='left',va='center',color=ink,fontsize=10,weight='bold')
        ax.set_yticks(range(4,-1,-1),names if not j else ['']*5)
        for edge in ax.spines.values():edge.set_visible(False)
        ax.set_xlim(0,maxv*1.18)
        ax.tick_params(length=0,pad=6,labelsize=10,colors=ink)
        ax.grid(axis='x',color='#dbe4ea',lw=.8,zorder=0)
        ax.set_title('Warm prefix cache' if not j else 'Cold start',fontsize=12,color=ink,loc='left',weight='bold')
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,['Correct via continuation','Correct via short answer'])],
               loc='center right',bbox_to_anchor=(.973,.786),frameon=False,ncol=2,fontsize=9)
    fig.text(.04,.066,'* Exploratory readout of the first short response in the backup policy. All other bars show timed engine runs.',fontsize=9.3,color='#445768')
    fig.savefig(R/'deadline.png',dpi=170)
    plt.close(fig)
if __name__=='__main__':draw()
