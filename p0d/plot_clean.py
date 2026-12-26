"""The separately frozen replication. Use only the checked summary tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from p0d.clean import S,arms,get

def draw():
    data=get(S/'summary.json')
    fig,ax=plt.subplots(1,2,figsize=(11,4.45),gridspec_kw={'width_ratios':[1.42,1]})
    fig.subplots_adjust(left=.18,right=.96,bottom=.22,top=.72,wspace=.28)
    dark='#153755';light='#07826b';gray='#4c6577'
    diff=data['primary']['eligible']['die']
    n=data['eligible']
    fig.text(.035,.89,'Finishing under a fixed deadline',weight='bold',fontsize=18,color=dark)
    fig.text(.035,.81,f'P0-D2   /   {n} unresolved competition problems   /   64 s per batch   /   warm prefix cache',fontsize=11,color=gray)
    names=['Continue','Return to cutoff','Finish at tail']
    top=max(data['cells'][c]['triggered']['correct'] for c in arms)
    for i,key in enumerate(arms):
        v=data['cells'][key]
        total=v['triggered']['correct']
        left=v['by_branch']['natural']
        ax[0].barh(2-i,left,height=.53,color=dark,zorder=3)
        ax[0].barh(2-i,total-left,left=left,height=.53,color=light,zorder=3)
        ax[0].text(total+.022*top,2-i,str(total),va='center',color=dark,weight='bold',fontsize=11)
        if total>left:
            ax[0].text(left/2,2-i,str(left),color='white',ha='center',va='center',weight='bold')
            ax[0].text((left+total)/2,2-i,str(total-left),color='white',ha='center',va='center',weight='bold')
    ax[0].set_ylim(-.6,2.6);ax[0].set_xlim(0,top*1.2)
    ax[0].set_yticks([2,1,0],names)
    ax[0].set_title('Correct answers',loc='left',size=11,color=dark,pad=7,weight='bold')
    ax[1].set_title('Return minus continue by die',loc='left',size=11,color=dark,pad=7,weight='bold')
    ax[1].bar(range(8,16),diff,color=[light if v>=0 else '#bc5d36' for v in diff],width=.63,zorder=3)
    ax[1].set_xticks(range(8,16))
    ax[1].set_ylim(min(0,min(diff))-1.2,max(1,max(diff))+1.25)
    for d,t in enumerate(diff,8):
        ax[1].text(d,t+(.22 if t>=0 else -.22),format(t,'+d') if t else '0',ha='center',va='bottom' if t>=0 else 'top',color=dark,weight='bold')
    ax[1].axhline(0,color=gray,linewidth=.9)
    for i,a in enumerate(ax):
        a.tick_params(length=0,pad=5,colors=gray)
        a.grid(axis='y' if i else 'x',color='#dae3ed')
        for edge in a.spines.values():edge.set_visible(False)
    fig.legend(handles=[Patch(color=c,label=t) for c,t in [(dark,'Correct via continuation'),(light,'Correct via short answer')]],
        loc='center left',bbox_to_anchor=(.159,.073),frameon=False,ncol=2)
    fig.text(.815,.07,'Physical die',ha='center',va='center',color=gray)
    fig.savefig(S/'replication.png',dpi=165)
    plt.close(fig)
if __name__=='__main__':draw()
