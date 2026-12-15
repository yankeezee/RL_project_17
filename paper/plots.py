"""Rebuild Figures 2--9 using only the archived CSVs. Run python plots.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import font_manager
ROOT = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(ROOT/'plot-data'/(name+'.csv'))

fonts = {f.name for f in font_manager.fontManager.ttflist}
serif = next(f for f in ['Times New Roman','Nimbus Roman','Liberation Serif','DejaVu Serif'] if f in fonts)
mpl.rcParams.update({
    'font.family':serif, 'mathtext.fontset':'stix', 'pdf.fonttype':42, 'ps.fonttype':42,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.55,
    'axes.axisbelow':True, 'axes.labelpad':3, 'hatch.linewidth':.45,
    'xtick.major.size':2.5, 'ytick.major.size':2.5, 'xtick.major.pad':2.4,
    'ytick.major.pad':2.4, 'xtick.major.width':.55, 'ytick.major.width':.55,
    'legend.frameon':False, 'legend.borderaxespad':0, 'legend.borderpad':0,
    'legend.columnspacing':1.45,'legend.handletextpad':.45,'legend.handlelength':1.9,
    'legend.labelspacing':.46,'lines.markeredgewidth':.7, 'axes.unicode_minus':True,
    'pdf.compression':9, 'figure.dpi':144
})
blue,red,black,gray='#0000FF','#FF0000','#000000','#626262'
series=['Kaggle','Laptop']
methods=['uniform','per','mixture','grouped']
names=['Uniform','PER','Mixture','Grouped PER']
colors=[black,blue,gray,red]
symbols=['^','s','D','o']
styles=[':', '-', '-.', '--']
labels=['Kaggle PER','Kaggle Grouped PER','Laptop PER','Laptop Grouped PER']
# Canvas dimensions in points. Wide plots are placed side by side, IEEE plots vertically.
sizes={'training':(131,234),'runs':(170,288),'recovery':(153,253),'intervals':(174,280),
       'sweeps':(162,262),'behavior':(150,264),'curves':(158,265),'sensitivity':(147,260)}

def chart(name, titles, legend=0, xlabel=False, left=34, right=7, top=5):
    global fig,axes,height,width,fs,chartname
    chartname=name
    width,height=(248 if compact else 440),sizes[name][int(compact)]
    fs=8.6 if compact else 9.5
    mpl.rcParams.update({'font.size':fs, 'xtick.labelsize':fs-.35, 'ytick.labelsize':fs-.35,
                         'legend.fontsize':fs-.4, 'axes.labelsize':fs})
    fig=plt.figure(figsize=(width/72,height/72))
    axes=[]
    nlines=2 if compact and legend==4 else int(legend>0)
    head=top+15*nlines
    foot=31+int(xlabel)*12
    slot_h=(height-head)/2 if compact else height-head
    slot_w=width if compact else width/2
    for i,title in enumerate(titles):
        x0=0 if compact else i*slot_w
        y0=(1-i)*slot_h if compact else 0
        # Both sets of ticks and both panel labels must be legible independently.
        a=fig.add_axes([(x0+left)/width,(y0+foot)/height,(slot_w-left-right)/width,
                        (slot_h-foot-5)/height])
        axes.append(a)
        a.tick_params(direction='out')
        fig.text((x0+(slot_w+left-right)/2)/width,(y0+7.5)/height,
                 r'$\mathbf{('+('a' if i==0 else 'b')+r')}$  '+title,
                 ha='center',va='center',size=fs+.55)
    return axes

def legend(handles, texts, cols=None, **kw):
    if cols is None: cols=2 if compact and len(handles)==4 else len(handles)
    if len(handles)==4 and cols==2:
        order=[0,2,1,3]
        handles=[handles[k] for k in order]
        texts=[texts[k] for k in order]
    fig.legend(handles,texts,loc='upper center',bbox_to_anchor=(.5,1-2/height),
               ncol=cols,**kw)

def output():
    folder=ROOT/('compact' if compact else 'figures')
    folder.mkdir(exist_ok=True)
    fig.canvas.draw()
    ext=fig.bbox
    for txt in fig.findobj(mpl.text.Text):
        if not txt.get_visible() or not txt.get_text(): continue
        b=txt.get_window_extent(fig.canvas.get_renderer())
        if b.width and b.height and (b.x0<-.1 or b.y0<-.1 or b.x1>ext.x1+.1 or b.y1>ext.y1+.1):
            raise ValueError(f'{chartname} compact={compact}: {txt.get_text()} outside canvas {b}, {ext}')
    fig.savefig(folder/(chartname+'.pdf'),metadata={'Title':chartname,'CreationDate':None})
    plt.close(fig)

def line(c,symbol='',ls='-',filled=True):
    return dict(color=c,ls=ls,marker=symbol,lw=1.05,ms=3.65,
                markerfacecolor=c if filled else 'white',markeredgecolor=c,markeredgewidth=.75)
def key(**kwargs): return Line2D([],[],**kwargs)
def fill(j):
    return dict(facecolor=['#4444FF','#FFF2F2','white','white'][j],
                edgecolor=[blue,red][j%2],hatch=[None,'////','....','xxxx'][j],linewidth=.65)
def patch(j):return Patch(**fill(j))
def both(i):return compact or i==0

def training():
    d=read('allocation')
    ax=chart('training',series,left=31,top=3)
    for i,(a,s) in enumerate(zip(ax,series)):
        a.axhline(0,color=black,lw=.5)
        for j,(m,c) in enumerate(zip(methods,colors)):
            y=d[(d.method==m)&(d.series==s)].excess.values
            a.bar(j,y.mean(),width=.57,facecolor=['#EEEEEE','#EAEAFF','#EEEEEE','#FFECEC'][j],
                  edgecolor=c,lw=.5,hatch='///' if j==3 else None)
            a.scatter(j+np.array([-.145,0,.145]),y,s=11,marker='o',facecolor=c,
                      edgecolor='white',linewidth=.3,zorder=4)
            a.plot([j-.3,j+.3],[y.mean()]*2,c=c,lw=1.2,zorder=3)
            label='0.00' if abs(y.mean())<.005 else f'{y.mean():+.2f}'.replace('-','−')
            a.text(j,max(0,y.max())+.2,label,ha='center',va='bottom',size=fs-.5)
        a.set_xticks(range(4),['Uniform','PER','Mixture','Grouped'])
        a.set_yticks(range(5));a.set_ylim(-.3,4.12);a.set_xlim(-.58,3.58)
        if both(i):a.set_ylabel('Draws − buffer (pp)')
    output()

def runs():
    p=read('phase_by_seed');w=read('run_length_by_seed')
    a,b=chart('runs',['Position in tagged run','Transitions per tagged run'],legend=3,left=33)
    a.axhline(0,color=black,lw=.55)
    for j,m in enumerate(['PER','Grouped']):
        ss=p[(p.collector=='per')&(p.rule==m)]
        y=ss.groupby('phase').excess_pp.mean().loc[['first','interior','last']].values
        x=np.arange(3)+.385*(j-.5)
        a.bar(x,y,width=.335,**fill(j))
        for xx,yy in zip(x,y):
            a.text(xx,yy+(.19 if yy>=0 else -.24),f'{yy:+.2f}'.replace('-','−'),ha='center',
                   va='bottom' if yy>=0 else 'top',fontsize=fs-.85)
    a.set_ylim(-4.4,6.35);a.set_xticks(range(3),['First','Interior','Last']);a.set_yticks([-3,0,3,6])
    a.set_xlim(-.52,2.52);a.set_ylabel('Excess share (pp)')
    opts=[line(blue,'s'),line(red,'o','--',False),line(black,'^',':')]
    for j,m in enumerate(['per','grouped','uniform']):
        y=w[w.collector==m].pivot(index='seed',columns='length',values='delta_replays')[['2-2','3-4','5-8','9+']].values
        for offset,yy in zip([-.07,0,.07],y):
            b.scatter(np.arange(4)+offset,yy,c=opts[j]['color'],s=6,alpha=.52,lw=0)
        b.plot(range(4),y.mean(0),**opts[j])
    b.set_xticks(range(4),['2','3–4','5–8','9+'])
    b.set_ylabel('Replays per record, last − first',fontsize=fs-.65)
    b.set_ylim(-.65,10);b.set_yticks([0,3,6,9]);b.set_xlim(-.17,3.17)
    from matplotlib.legend_handler import HandlerTuple
    legend([(patch(0),key(**opts[0])),(patch(1),key(**opts[1])),key(**opts[2])],
           ['PER','Grouped PER','Uniform'],handler_map={tuple:HandlerTuple(ndivide=None,pad=.3)},
           handlelength=3.0,columnspacing=1.15)
    output()

def recovery():
    d=read('td')
    ax=chart('recovery',series,legend=3,left=37)
    for i,(a,s) in enumerate(zip(ax,series)):
        for j,m in enumerate(['per','grouped']):
            u=d[(d.condition=='burst25_L4')&(d.scope!='all')&(d.series==s)&(d.method==m)].set_index('phase').loc[['available','onset','ongoing','recovery']]
            x=np.arange(4)+.36*(j-.5)
            a.bar(x,u.mean_abs_td,width=.315,**fill(j))
            a.scatter(x,u.full_input_same_action_abs_td,s=17,facecolor='white',edgecolor=black,lw=.8,zorder=3)
        a.set_xticks(range(4),['Stable','Onset','Ongoing','Recovery'])
        a.set_xlim(-.52,3.52);a.set_ylim(0,.08);a.set_yticks([0,.02,.04,.06,.08])
        if both(i):a.set_ylabel('Mean absolute residual')
    legend([patch(0),patch(1),key(color=black,mfc='white',marker='o',ms=4,ls='none')],
           ['PER','Grouped PER','Full delivery, same action'],handlelength=1.3,columnspacing=1.0)
    output()

def intervals():
    d=read('contrasts')
    ax=chart('intervals',series,legend=2,left=50,right=11,xlabel=True)
    for i,(a,s) in enumerate(zip(ax,series)):
        a.axvline(0,c=black,lw=.6,ls=(0,(4,3)))
        a.set_yticks(range(4),[r'Early 8, $R$',r'Early 8, $D$',r'L8, $R$',r'L8, $D$'])
        for j in range(4):
            cond='early8' if j<2 else 'burst25_L8'
            q=d[(d.series==s)&(d.condition==cond)&(d.panel==('sweep' if j<2 else 'extension'))&(d.metric==('gap' if j%2 else 'relative_robustness'))].iloc[0]
            a.plot([q.cross_lo,q.cross_hi],[j,j],lw=.95,c=black,marker='|',ms=5,mew=.8)
            a.plot([q.fixed_lo,q.fixed_hi],[j,j],lw=3.0,c=blue,solid_capstyle='butt')
            a.scatter(q.point_pp,j,c=black,s=19,edgecolor='white',zorder=4,lw=.65)
        a.set_xlim(-16.5,16.5);a.set_xticks([-15,-10,-5,0,5,10,15]);a.set_ylim(-.48,3.48)
        a.set_xlabel('Contrast (pp)')
    legend([key(c=blue,lw=3),key(c=black,marker='|',ms=5,lw=.95)],
           ['Scenario IDs','Scenario IDs and training seeds'])
    output()

def sweepdata():
    p=read('performance')
    return p[p.panel=='sweep']

def sweeps():
    p=sweepdata()
    ax=chart('sweeps',['Forced gap (decisions)','Independent loss (%)'],legend=4,left=31,right=9)
    handles=[]
    for i,(a,x,prefix) in enumerate(zip(ax,[[0,2,4,8,12,16],[0,10,25,40,50]],['early','indep'])):
        for s,ls in zip(series,['-','--']):
            for m,c,mk in [('per',blue,'s'),('grouped',red,'o')]:
                y=p[(p.series==s)&(p.method==m)].set_index('condition').loc[['clean']+[prefix+str(o) for o in x[1:]]]
                handle,=a.plot(x,y.hit_pct,**line(c,mk,ls,ls=='-'))
                if i==0:handles.append(handle)
        a.set_ylim(5,28);a.set_yticks([5,10,15,20,25]);a.set_xticks(x)
        if both(i):a.set_ylabel('Hit rate (%)')
    legend(handles,labels)
    output()

def behavior():
    p=sweepdata()
    ax=chart('behavior',['Any action changed','Outcome changed'],legend=4,left=33)
    for i,(a,field) in enumerate(zip(ax,['action_change_pct','changed_outcome_pct'])):
        for j,(s,m) in enumerate([('Kaggle','per'),('Kaggle','grouped'),('Laptop','per'),('Laptop','grouped')]):
            y=p[(p.series==s)&(p.method==m)].set_index('condition').loc[['burst25_L8','burst25_L4','indep25','early8']]
            a.bar(np.arange(4)+.197*(j-1.5),y[field],width=.177,**fill(j))
        a.set_xticks(range(4),['L8','L4','IID 25%','Early 8'])
        a.set_xlim(-.52,3.52)
        a.set_ylim(0,105 if i==0 else 20);a.set_yticks(range(0,101,25) if i==0 else range(0,21,5))
        a.set_ylabel('Episodes (%)')
    legend([patch(j) for j in range(4)],labels,handlelength=1.4)
    output()

def curves():
    d=read('curves')
    ax=chart('curves',series,legend=4,xlabel=True,left=31,right=11)
    handles=[]
    for i,(a,s) in enumerate(zip(ax,series)):
        for m,c,ls in zip(methods,colors,styles):
            sub=d[(d.series==s)&(d.condition=='burst25_L4')&(d.sampler==m)]
            y=sub.pivot(index='step',columns='seed',values='train_hit_rate').rolling(10,min_periods=1).mean()*100
            handle,=a.plot(y.index/1000,y.mean(axis=1),c=c,lw=.88,ls=ls)
            if i==0:handles.append(handle)
        a.set_xlim(0,300);a.set_xticks([0,100,200,300]);a.set_ylim(0,34);a.set_yticks([0,10,20,30])
        a.set_xlabel('Decisions (thousands)')
        if both(i):a.set_ylabel('Training hit rate (%)')
    legend(handles,names,handlelength=2.6)
    output()

def sensitivity():
    a,b=chart('sensitivity',[r'Priority exponent $\alpha$',r'Importance exponent $\beta$'],left=34,right=8,top=3)
    z=read('alpha_by_seed');z=z[(z.collector=='per')&(z.subset=='all')].groupby('alpha').mean(numeric_only=True)
    a.axhline(0,c=black,lw=.5)
    for col,c,lab,m,ls in [('last_pp',blue,'Last','s','-'),('all_tagged_pp',black,'All tagged','o','--'),('other_tagged_pp',red,'Others','^',':')]:
        a.plot(z.index,z[col],label=lab,**line(c,m,ls,ls=='-'))
    a.legend(loc='upper left',bbox_to_anchor=(.035,.99),fontsize=fs-.8,handlelength=1.55)
    a.set_xticks(z.index);a.set_ylim(-3,9);a.set_ylabel('Allocation excess (pp)')
    a.set_yticks([-2,0,2,4,6,8])
    z=read('beta')
    for name,c,m,ls in [('PER',blue,'s','-'),('Grouped',red,'o','--')]:
        y=z[z.rule==name].groupby('beta').share.mean()
        b.plot(y.index,y,label='Grouped PER' if name=='Grouped' else name,**line(c,m,ls,ls=='-'))
    b.set_xticks([0,.4,.7,1]);b.set_ylim(26.9,32.2);b.set_yticks([27,28,29,30,31,32]);b.set_ylabel('Tagged coefficient share (%)')
    b.legend(loc='upper right',bbox_to_anchor=(.98,.97),fontsize=fs-.65)
    output()

if __name__=='__main__':
    for compact in [False,True]:
        for draw in (training,runs,recovery,intervals,sweeps,behavior,curves,sensitivity):
            draw()
    print('Wrote eight pairs of vector plots using',serif)
