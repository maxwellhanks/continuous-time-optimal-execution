"""Generate numerical results and plots from the saved weights."""
import csv
import numpy as np
from scipy.stats import norm
import torch
from train import OUT,SEEDS,restore,schedule,chain,evaluate,RHO,fractions,N
from benchmarks import continuous,grid,cost,switching
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
FIG = Path('Figures')
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#182d42','axes.edgecolor':'#577183','axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.grid':True,'grid.alpha':.18,
                     'axes.axisbelow':True,'pdf.fonttype':42,'lines.linewidth':1.7,
                     'legend.frameon':False,'axes.titlesize':10})
blue,red,green,gray = '#165784','#be4c22','#008474','#627485'

def write(name,header,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        wr = csv.writer(f)
        wr.writerow(header.split())
        wr.writerows(rows)

def save(fig,name):
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    fig.savefig(FIG/(name+".png"),dpi=185,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)

def simulation():
    rng = np.random.default_rng(202606)
    x = grid(2,4,N)[1]
    mu = cost(x,2,0)
    var = cost(x,2,1)-mu
    draws = []
    for _ in range(20):
        Z,Y = rng.standard_normal((2,5000,N))
        draws.append(mu-(Z*(x[:-1]+x[1:])/2 + Y*(x[1:]-x[:-1])/np.sqrt(12)).sum(1)/np.sqrt(N))
    s = np.concatenate(draws)
    z = norm.ppf(.95)
    tail = mu + np.sqrt(var)*norm.pdf(z)/.05
    write('simulation','type mean variance quantile95 ES95',[
        ['theory',mu,var,mu+z*np.sqrt(var),tail],
        ['sample',s.mean(),s.var(ddof=1),np.quantile(s,.95),np.sort(s)[-5000:].mean()]])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(6.18,2.55))
    t = np.linspace(0,1,301)
    for r,c,ls in [(0,gray,'--'),(1,green,'-'),(4,blue,'-'),(16,red,'-')]:
        a = np.sqrt(r)
        ax.plot(t,np.sinh(a*(1-t))/np.sinh(a) if a else 1-t,ls,color=c,label=f'{a:g}' if r else '0 (TWAP)')
    ax.set(title='A   Inventory by urgency',xlabel='Time',ylabel='Inventory',xlim=(0,1),ylim=(0,1.02))
    ax.legend(title=r'$\gamma$',fontsize=8,handlelength=1.4,labelspacing=.25)
    bx.hist(s,bins=60,density=True,color='#a9c9da')
    u = np.linspace(mu-4*np.sqrt(var),mu+4*np.sqrt(var),501)
    bx.plot(u,norm.pdf(u,mu,np.sqrt(var)),color=blue,label='Gaussian')
    bx.axvline(mu+z*np.sqrt(var),color=red,ls='--',label='95th percentile')
    bx.set(title='B   Shortfall at $\\gamma=2$',xlabel='Implementation shortfall',ylabel='Density',xlim=(-.6,3.65))
    bx.legend(fontsize=7,loc='upper right',handlelength=1.2,bbox_to_anchor=(1.08,1.02))
    save(fig,'benchmark')

@torch.no_grad()
def deterministic():
    sched,rows,convergence = [],[],[]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(6.18,2.65))
    train = np.genfromtxt(OUT/'training.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for p,m,c,lab in [(2,'lq',blue,'Quadratic'),(1.5,'power',red,'Power')]:
        value,e = continuous(p,4)
        for n in [8,16,32,64,128,256]:
            g,x,err = grid(p,4,n)
            convergence.append([m,n,g,g-value,err])
        opt = grid(p,4,N)[0]
        tr = train[train['model']==m]
        data = tr['cost'].reshape(len(SEEDS),-1)
        steps = tr['update'][:data.shape[1]]
        gaps = (data-opt)/opt*1e4
        ax.fill_between(steps+1,gaps.min(0),gaps.max(0),color=c,alpha=.15)
        ax.plot(steps+1,np.median(gaps,0),'.-',color=c,label=lab)
        zs = np.r_[.25,1,4,9,16,np.arange(.05,9,.1)]
        refs = [grid(p,z,N)[0] for z in zs]
        ac = [grid(2,z,N)[1] for z in zs]
        profiles = []
        for seed in SEEDS:
            model = restore(m,seed)
            js,xs = schedule(model,p,torch.tensor(zs))
            profiles.append(1e4*(js.numpy()[5:]/refs[5:]-1))
            for i,z in enumerate(zs):
                v,e = continuous(p,z)
                j = js[i].item()
                x = xs[i].numpy()
                assert abs(cost(x,p,z)-j)<1e-12 and j>=refs[i]-1e-12 and refs[i]>=v-1e-11
                if i==2: sched.append([m,seed,*np.rint(x*10**12).astype(np.int64)])
                rows.append([m,seed,'table' if i < 5 else 'sweep',z,v,refs[i],j,1+z/3,cost(ac[i],p,z),1e4*(j/refs[i]-1),1e4*(j/v-1)])
        bx.fill_between(zs[5:],np.min(profiles,0),np.max(profiles,0),color=c,alpha=.15)
        bx.plot(zs[5:],np.median(profiles,0),color=c,label=lab)
    ax.set(xscale='log',yscale='log',title=r'A   Training history ($z_0=4$)',xlabel='Updates + 1',ylabel='Excess cost (bp)')
    ax.legend(fontsize=8)
    bx.set(yscale='log',title='B   Final policy across risks',xlabel=r'Initial risk parameter $z_0$',ylabel='Excess cost (bp)',xlim=(0,9))
    bx.legend(fontsize=8)
    save(fig,'learning')
    write('schedules','model seed '+' '.join('x'+str(i) for i in range(N+1)),sched)
    write('deterministic','model seed panel risk continuous grid network twap quadratic_schedule grid_bp continuous_bp',rows)
    write('mesh','model N grid gap tangent_error',convergence)

@torch.no_grad()
def stochastic():
    rows = []
    ks = {m:[fractions(restore(m,seed)).numpy() for seed in SEEDS] for m in ['nominal','mixture']}
    static = grid(2,RHO.mean(),N)[1]
    blind = np.tile((static[1:]/static[:-1])[:,None],(1,2))
    fixed = evaluate(1.)[1]
    for a in [.1,.3,1.,3.,8.,16.]:
        v = switching(a,RHO).mean()
        assert abs(v-switching(a,RHO,1e-5).mean())<1e-9
        opt = evaluate(a)[0].mean()
        assert opt>=v
        for m,policies in {**ks,'blind':[blind],'fixed':[fixed]}.items():
            for seed,k in zip(SEEDS,policies):
                j = evaluate(a,k)[0].mean()
                assert j>=opt-1e-12
                rows.append([a,m,seed if len(policies)>1 else 0,v,opt,j,1e4*(j/opt-1)])
    write('switching','intensity policy seed continuous grid cost grid_bp',rows)

if __name__=='__main__':
    simulation()
    deterministic()
    stochastic()
