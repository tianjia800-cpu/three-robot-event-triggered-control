"""Unicycle plant, observation process, exploration GP and local analytic QPs."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

DT=.05
XI=1.
BETA=3.
SLACK_WEIGHT=100.
CLF_RATE=.8
EST_RATE_BOUND=.18   # Per planar coordinate, as assumed in the original reproduction.
LANDMARKS={
    # Marker centers read from the two printed axes (metres, approximate).
    'three_clear': [],
    'three_obstacles': [(-.99,.35),(-.38,-.37),(.29,-.52)],
    'three_detail': [(-1.01,.30),(-.41,-.44),(.24,-.65)],
    'four_obstacles': [(-1.20,.10),(.90,1.00),(.80,-1.00),(.50,-2.00)],
    'four_printed': [(-1.20,.10),(.90,1.00),(.80,-1.00),(.50,-2.00)],
}
# The prose specifies three static obstacles. Reuse the three-car layout to hold the obstacle field fixed.
LANDMARKS['four_three_obstacles']=LANDMARKS['three_obstacles']
MODES=('raw','clock','event')
VS=np.linspace(-1.,1.,5)
WS=np.linspace(-2.,2.,5)
ACTIONS=np.array([(v,w) for v in VS for w in WS])
LOCAL_DIM=12
HISTORY_DIM=LOCAL_DIM*2+2

def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi

def scene(name):
    if name.startswith('three'):
        p=np.array([[-2.5,-2.5],[-2.5,2.5],[2.5,-2.5]])
        goals=np.array([[2.5,2.3],[1.2,.65],[.3,1.]])
    else:
        p=np.array([[-2.5,-2.5],[-1.,2.5],[1.,-2.5],[2.5,-2.5]])
        goals=np.array([[-2.5,2.5],[0.,2.5],[-1.,2.3],[-.5,2.7]])
        if name=='four_printed':
            p=np.array([[-2.5,-2.5],[-1.,-2.5],[1.,-2.5],[2.,-2.5]])
            goals=np.array([[-2.30,2.45],[.18,2.40],[-1.,2.30],[-.45,2.65]])
    theta=np.arctan2((goals-p)[:,1],(goals-p)[:,0])
    return np.column_stack((p,theta)),goals,np.asarray(LANDMARKS[name],dtype=float).reshape(-1,2)

def integrate(state,action):
    # Midpoint rule for Eq. (53); yaw dynamics are exactly integrable.
    th=state[...,2]+.5*DT*action[...,1]
    c,s=np.cos(th),np.sin(th)
    speed=action[...,0]-.1*c
    return state+np.stack([DT*c*speed,DT*s*speed,DT*action[...,1]],axis=-1)*np.array([1,1,1])

def safety_value(p):
    diff=p[..., :,None,:]-p[...,None,:,:]
    return np.sum(diff*diff,axis=(-1,-2))-XI**2

def goal_value(p,goals):
    return np.sum((p-goals)**2,axis=-1)

def posterior(seed):
    rng=np.random.default_rng(seed+77001)
    # Collect independent short exploration trajectories; noisy finite-difference labels.
    x=np.empty((8,3))
    x[:,:2]=rng.uniform(-2,2,(8,2))
    x[:,2]=rng.uniform(-np.pi,np.pi,8)
    aa=[];yy=[]
    for _ in range(16):
        u=rng.uniform([-1.,-2.],[1.,2.],(8,2))
        nxt=integrate(x,u)
        th=x[:,2]+.5*DT*u[:,1]
        b=np.stack([np.cos(th)*u[:,0],np.sin(th)*u[:,0],u[:,1]],-1)
        yy.append((nxt-x)/DT-b+rng.normal(0,.01,(8,3)))
        aa.append(th);x=nxt
    angles=np.concatenate(aa);Y=np.concatenate(yy)
    features=lambda a: np.stack([np.cos(a),np.sin(a)],-1)
    X=features(angles)
    kernel=lambda u,v: np.exp(-.5*np.sum((u[:,None,:]-v[None,:,:])**2,axis=-1))
    chol=cho_factor(kernel(X,X)+(.01**2+1e-10)*np.eye(len(X)),lower=True)
    grid=np.linspace(-np.pi,np.pi,2049)
    K=kernel(X,features(grid))
    mu=K.T@cho_solve(chol,Y)
    L=solve_triangular(chol[0],K,lower=True)
    sig=np.sqrt(np.maximum(0,1-np.sum(L*L,axis=0)))
    return np.column_stack([mu,sig]),X,Y

def gp_predict(tables,theta):
    t=(theta+np.pi)%(2*np.pi)*(2048/(2*np.pi))
    i=np.floor(t).astype(np.int32)
    ids=np.arange(len(tables)).reshape((len(tables),)+(1,)*(theta.ndim-1))
    return tables[ids,i]+(t-i)[...,None]*(tables[ids,i+1]-tables[ids,i])

def observe(est,goals,obstacles):
    p=est[...,:2];th=est[...,2]
    d=goals-p;c,s=np.cos(th),np.sin(th)
    def body(v):
        return np.stack([c*v[...,0]+s*v[...,1],-s*v[...,0]+c*v[...,1]],-1)/5
    r=p[...,None,:,:]-p[..., :,None,:]
    n=p.shape[-2]
    if n==3:
        neigh=r[...,~np.eye(n,dtype=bool),:].reshape(*p.shape[:-2],n,2,2)
    else:
        scores=np.sum(r*r,axis=-1)+np.eye(n)*1e14
        ids=np.argsort(scores,axis=-1)[...,:2]
        neigh=np.take_along_axis(r,ids[...,None],axis=-2)
    if len(obstacles):
        rel=obstacles-p[...,None,:]
        nearest=np.argmin(np.sum(rel*rel,axis=-1),axis=-1)
        ob=body(np.take_along_axis(rel,nearest[...,None,None],axis=-2)[...,0,:])
    else:
        ob=np.zeros_like(d)
    return np.concatenate([body(d),np.stack([c,s],-1),p/5,body(neigh[...,0,:]),body(neigh[...,1,:]),ob],axis=-1).astype(np.float32)

def observer_update(est,action,truth_new,gpr,noise):
    # Predict then correct using a noisy position/heading sensor. The controller never receives truth.
    th=est[...,2]+.5*DT*action[...,1]
    predicted=est+DT*(np.stack([np.cos(th)*action[...,0],np.sin(th)*action[...,0],action[...,1]],-1)+gpr[...,:3])
    innovation=truth_new+noise-predicted
    innovation[...,2]=wrap(innovation[...,2])
    ans=predicted+.16*innovation
    ans[...,2]=wrap(ans[...,2])
    return ans

def qp_terms(est,goals,obstacles,gp):
    """Store exact local row coefficients, including neighbors' raw-speed coefficients."""
    p=est[...,:2];n=p.shape[-2]
    e=np.stack([np.cos(est[...,2]),np.sin(est[...,2])],-1)
    r=p[..., :,None,:]-p[...,None,:,:]
    grad=2*np.sum(r,axis=-2)
    coeff_self=np.sum(grad*e,axis=-1)
    coeff_other=-2*np.sum(r*e[...,None,:,:],axis=-1)
    gp_vel=gp[...,:2];rad=BETA*gp[...,3]
    # Assumed bound for the x/y estimation-error derivative, per coordinate.
    err_bound=EST_RATE_BOUND
    drift=np.sum(grad*gp_vel,axis=-1)-2*np.sum(r*gp_vel[...,None,:,:],axis=(-1,-2))
    uncertainty=(np.sum(abs(grad),-1)*rad+2*np.sum(abs(r)*rad[...,None,:,None],axis=(-1,-2)))
    deriv_bound=err_bound*(np.sum(abs(grad),-1)+2*np.sum(abs(r),axis=(-1,-2)))
    baseline=-.5*(np.sum(r*r,axis=(-1,-2))-XI**2)-drift-uncertainty+deriv_bound
    goal_r=p-goals
    c=2*np.sum(goal_r*e,axis=-1)
    d=CLF_RATE*np.linalg.norm(goal_r,axis=-1)+2*np.sum(goal_r*gp_vel,axis=-1)+2*np.sum(abs(goal_r),axis=-1)*(rad+err_bound)
    lo=np.full_like(c,-1.);hi=np.ones_like(c);impossible=np.zeros_like(c,dtype=bool)
    if len(obstacles):
        ro=p[...,None,:]-obstacles
        ao=2*np.sum(ro*e[...,None,:],axis=-1)
        bo=-.5*(np.sum(ro*ro,axis=-1)-.1**2)-2*np.sum(ro*gp_vel[...,None,:],axis=-1)+2*np.sum(abs(ro),axis=-1)*(rad+err_bound)[...,None]
        ratio=bo/np.where(abs(ao)>1e-10,ao,1.)
        lo=np.maximum(lo,np.max(np.where(ao>1e-10,ratio,-np.inf),axis=-1))
        hi=np.minimum(hi,np.min(np.where(ao< -1e-10,ratio,np.inf),axis=-1))
        impossible=np.any((abs(ao)<=1e-10)&(bo>1e-9),axis=-1)
    # A fixed four-slot representation is shared by 2-, 3- and 4-agent learners.
    pad=np.zeros((*c.shape,4))
    pad[...,:n]=coeff_other
    return np.concatenate([np.stack([coeff_self,baseline,c,d,lo,hi,impossible.astype(float)],-1),pad],-1)

def speed_bounds(terms,v):
    """Hard local bounds given all agents' proposed speeds, before CLF correction."""
    n=v.shape[-1]
    a,b0,_,_,lo,hi,impossible=np.moveaxis(terms[...,:7],-1,0)
    b=b0-np.sum(terms[...,7:7+n]*v[...,None,:],axis=-1)
    ratio=b/np.where(np.abs(a)>1e-10,a,1)
    low=np.maximum(lo,np.where(a>1e-10,ratio,-np.inf))
    high=np.minimum(hi,np.where(a< -1e-10,ratio,np.inf))
    infeasible=(low>high+1e-9)|((abs(a)<=1e-10)&(b>1e-9))|(impossible>.5)
    return low,high,infeasible

def violates_bounds(v,low,high,infeasible):
    return (v<low-1e-8)|(v>high+1e-8)|infeasible

def apply_filter(terms,action,mode):
    """Exact solution of the one-speed QP after eliminating its nonnegative CLF slack."""
    c,d=terms[...,2],terms[...,3]
    v=action[...,0]
    low,high,infeasible=speed_bounds(terms,v)
    need=violates_bounds(v,low,high,infeasible)|(c*v+d>1e-8)
    called=(mode==1)|((mode==2)&need)
    fail=called&infeasible
    result=action.copy()
    sel=called & ~infeasible
    vr,cr,dr=v[sel],c[sel],d[sel]
    uncon=np.where(cr*vr+dr>0,(vr-SLACK_WEIGHT*cr*dr)/(1+SLACK_WEIGHT*cr*cr),vr)
    result[...,0][sel]=np.clip(uncon,low[sel],high[sel])
    result[...,0][fail]=0.   # A flagged infeasible QP uses a bounded stop fallback.
    return result,called,fail

def reward(old,new,goals):
    # Delta denotes a DECREASE over one step for both V and h.
    return .5*((goal_value(old,goals)-goal_value(new,goals))-(safety_value(old)-safety_value(new)))

def initial_error(n):
    e=np.zeros((n,3))
    e[:,0]=[-.037,-.037,.05,-.045][:n]
    return e
