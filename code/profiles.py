"""Illustrate first-order conditions and the mesh error."""
from evaluate import plt,blue,red,green,gray,save,np,grid,continuous,OUT
from scipy.integrate import solve_ivp
fig,(ax,bx) = plt.subplots(1,2,figsize=(6.18,2.62))
t = np.linspace(0,1,301)
z = 4
for p,c,l in [(2,blue,'Quadratic'),(1.5,red,'Power')]:
    value,e = continuous(p,z)
    sol = solve_ivp(lambda t,x:-((e+z*x*x)/(p-1))**(1/p),(0,1),[1.],t_eval=t,
                    rtol=1e-12,atol=1e-14)
    x = sol.y[0]
    assert abs(x[-1])<1e-10
    ax.plot(t,((e+z*x*x)/(p-1))**(1/p),color=c,label=l)
    n = np.array([8,16,32,64,128,256])
    bx.loglog(n,[grid(p,z,k)[0]-value for k in n],'o-',ms=4,color=c,label=l)
ax.axhline(1,color=gray,ls='--',label='TWAP')
ax.set(title='A   Optimal trading rates',xlabel='Time',ylabel='Shares per unit time',xlim=(0,1),ylim=(0,4.25))
bx.set(title='B   Cost of discrete trading',xlabel='Number of intervals',ylabel='Grid cost less continuous value')
bx.set_xticks(n,labels=n)
for a in (ax,bx): a.legend(fontsize=8)
save(fig,'profiles')
