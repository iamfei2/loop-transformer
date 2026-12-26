from followup.design import ROOT,load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def draw():
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.3,1.3]})
    colors=['#06675D','#CA582E']
    for ax in axes:
        for s in ax.spines.values():s.set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e0e3e7')
    left=axes[0]
    dat=load(ROOT/'cost-summary.json')['short_leave_board']['spill']
    names=['action','constant','additive','joint','load']
    vals=[dat[n]['mae_ms'] for n in names]
    left.barh(np.arange(5),vals,color=[colors[0],'#a7b6c8','#a7b6c8',colors[1],'#a7b6c8'],height=.59)
    left.set_yticks(np.arange(5),['New count','Constant','Additive','Joint','Background'])
    for i,v in enumerate(vals):left.text(v+1,i,f'{v:.1f}',va='center',fontsize=10)
    left.set_xlim(0,94)
    left.set_xticks([0,20,40,60,80])
    left.set_xlabel('Held-out board MAE (ms)')
    left.set_title('A    Background delay',loc='left',weight='bold',pad=22)
    left.invert_yaxis()
    methods=['retry_stop','margin','length_margin','calibrated','calibrated_token']
    labels=['Retry then stop','Vote margin','Margin + length','Calibrated','Gain / token']
    fixed=load(ROOT/'hard-replay.json')
    capped=load(ROOT/'hard-tokens.json')
    for k,a in zip(['2','4'],axes[1:]):
        for j,df in enumerate([fixed,capped]):
            m=df[k]['metrics']
            delta=[m[n]['correct']-m['uniform']['correct'] for n in methods]
            y=np.arange(len(delta))+(j-.5)*.33
            a.barh(y,delta,color=colors[j],height=.26,label=['Same sample cap','Same token cap'][j])
            for i,v in enumerate(delta):a.text(v+(0.24 if v>=0 else -.24),y[i],f'{v:+d}' if v else '0',
                                   va='center',ha='left' if v>=0 else 'right',color=colors[j],fontsize=10)
        a.set_yticks(np.arange(len(labels)),labels)
        a.axvline(0,c='#5b6370',linewidth=.8)
        a.set_title(('B' if k=='2' else 'C')+'    Uniform '+k+'× reference',loc='left',weight='bold',pad=22)
        a.set_xlabel('Extra correct answers out of 255')
        a.invert_yaxis()
    lo=min(a.get_xlim()[0] for a in axes[1:]);hi=max(a.get_xlim()[1] for a in axes[1:])
    for a in axes[1:]:a.set_xlim(min(-1,lo-1),hi+2)
    axes[2].legend(loc='upper right',bbox_to_anchor=(1,1.09),ncols=2,frameon=False,fontsize=8)
    fig.suptitle('P0-B   /   Qwen3-8B     •     64-token timing probe and offline MATH replay',fontsize=16,weight='bold',x=.01,ha='left')
    fig.savefig(ROOT/'comparison.png',dpi=145)
if __name__=='__main__':draw()
