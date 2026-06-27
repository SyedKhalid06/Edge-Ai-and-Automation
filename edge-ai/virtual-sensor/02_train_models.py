"""Stage 2: train and compare four forecasting models, all from scratch in NumPy.
  M1 Persistence  - naive baseline (predict = last seen coolant temp)
  M2 Ridge linear - linear regression on flattened window + last-value feature
  M3 MLP          - 2-layer perceptron on summarized window features
  M4 GRU          - gated recurrent unit reading the raw 60-step sequence
Honest test set = held-out drives, never seen in training.

Reads ./data/clean_dataset.npz (produced by 01_prepare_data.py).
"""
import os, json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D=os.environ.get("VSENSOR_OUT", "data")
z=np.load(os.path.join(D,"clean_dataset.npz"),allow_pickle=True)
Xtr,Ytr,Xte,Yte=z["Xtr"],z["Ytr"],z["Xte"],z["Yte"]
WIN=int(z["win"]); F=Xtr.shape[-1]
print(f"Loaded train {Xtr.shape}  test {Xte.shape}")

# Subsample training windows for tractable from-scratch training; keep full test.
rng=np.random.default_rng(0)
idx=rng.permutation(len(Xtr))[:9000]
Xtr,Ytr=Xtr[idx],Ytr[idx]
print(f"Training on {len(Xtr):,} subsampled windows; test stays full ({len(Xte):,})")

# Target normalization (helps every model train evenly).
ym,ys=Ytr.mean(),Ytr.std()
ytr=(Ytr-ym)/ys
def metrics(pred,true):
    e=pred-true
    rmse=float(np.sqrt(np.mean(e**2)))
    mae=float(np.mean(np.abs(e)))
    mape=float(np.mean(np.abs(e)/np.clip(np.abs(true),1,None))*100)
    return dict(rmse=rmse,mae=mae,mape=mape)

results={}
# coolant temp is the last feature; un-standardize last seen value:
fm=z["feat_mean"]; fs=z["feat_std"]
def last_coolant(X):  # X standardized -> real coolant temp at end of window
    return X[:,-1,-1]*fs[-1]+fm[-1]

# --- M1 Persistence -----------------------------------------------------
pred=last_coolant(Xte)
results["M1_persistence"]=metrics(pred,Yte)
print("M1 persistence :",results["M1_persistence"])

# --- M2 Ridge linear regression (closed form) ---------------------------
def feats_flat(X):
    # summarize each window: mean+std+last of every signal, + last coolant.
    m=X.mean(1); s=X.std(1); l=X[:,-1,:]
    return np.concatenate([m,s,l,np.ones((len(X),1),np.float32)],1)
Ptr=feats_flat(Xtr); Pte=feats_flat(Xte)
lam=10.0
A=Ptr.T@Ptr+lam*np.eye(Ptr.shape[1])
w=np.linalg.solve(A,Ptr.T@ytr)
pred=(Pte@w)*ys+ym
results["M2_ridge"]=metrics(pred,Yte)
print("M2 ridge       :",results["M2_ridge"])

# --- M3 MLP (2 hidden layers, manual backprop, Adam) --------------------
def adam_init(shape):
    return dict(w=np.zeros(shape),m=np.zeros(shape),v=np.zeros(shape))
def adam_step(st,g,lr,t):
    st["m"]=0.9*st["m"]+0.1*g
    st["v"]=0.999*st["v"]+0.001*g*g
    mh=st["m"]/(1-0.9**t); vh=st["v"]/(1-0.999**t)
    st["w"]-=lr*mh/(np.sqrt(vh)+1e-8)

Ftr=feats_flat(Xtr); Fte=feats_flat(Xte)
fmean=Ftr.mean(0); fstd=Ftr.std(0)+1e-6
Ftr=(Ftr-fmean)/fstd; Fte=(Fte-fmean)/fstd
nin=Ftr.shape[1]; H1,H2=48,24
g=np.random.default_rng(1)
W1=adam_init((nin,H1)); W1["w"]=g.normal(0,np.sqrt(2/nin),(nin,H1))
b1=adam_init((H1,))
W2=adam_init((H1,H2)); W2["w"]=g.normal(0,np.sqrt(2/H1),(H1,H2))
b2=adam_init((H2,))
W3=adam_init((H2,1)); W3["w"]=g.normal(0,np.sqrt(2/H2),(H2,1))
b3=adam_init((1,))
def relu(x): return np.maximum(0,x)
t0=time.time(); t=0
for ep in range(22):
    perm=g.permutation(len(Ftr))
    for s in range(0,len(Ftr),512):
        bi=perm[s:s+512]
        x=Ftr[bi]; y=ytr[bi][:,None]
        z1=x@W1["w"]+b1["w"]; a1=relu(z1)
        z2=a1@W2["w"]+b2["w"]; a2=relu(z2)
        out=a2@W3["w"]+b3["w"]
        d=(out-y)*(2/len(bi)); t+=1
        gW3=a2.T@d; gb3=d.sum(0)
        da2=d@W3["w"].T; dz2=da2*(z2>0)
        gW2=a1.T@dz2; gb2=dz2.sum(0)
        da1=dz2@W2["w"].T; dz1=da1*(z1>0)
        gW1=x.T@dz1; gb1=dz1.sum(0)
        for st,gr in [(W1,gW1),(b1,gb1),(W2,gW2),(b2,gb2),(W3,gW3),(b3,gb3)]:
            adam_step(st,gr,2e-3,t)
def mlp_fwd(x):
    a1=relu(x@W1["w"]+b1["w"]); a2=relu(a1@W2["w"]+b2["w"])
    return (a2@W3["w"]+b3["w"])[:,0]
pred=mlp_fwd(Fte)*ys+ym
results["M3_mlp"]=metrics(pred,Yte)
print(f"M3 mlp         : {results['M3_mlp']}  ({time.time()-t0:.1f}s)")

# --- M4 GRU (from scratch: forward, BPTT, Adam) -------------------------
HID=24
def gp(shape,sd): return adam_init(shape) | {"w":g.normal(0,sd,shape)}
Wz=gp((F+HID,HID),0.1); Wr=gp((F+HID,HID),0.1); Wh=gp((F+HID,HID),0.1)
bz=adam_init((HID,)); br=adam_init((HID,)); bh=adam_init((HID,))
Wo=gp((HID,1),0.1); bo=adam_init((1,))
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def gru_fwd(X,cache=False):
    B,T,_=X.shape
    h=np.zeros((B,HID)); cc=[]
    for t_ in range(T):
        xt=X[:,t_,:]; xh=np.concatenate([xt,h],1)
        zt=sig(xh@Wz["w"]+bz["w"])
        rt=sig(xh@Wr["w"]+br["w"])
        xhr=np.concatenate([xt,rt*h],1)
        ht=np.tanh(xhr@Wh["w"]+bh["w"])
        hnew=(1-zt)*h+zt*ht
        if cache: cc.append((xt,h,xh,zt,rt,xhr,ht))
        h=hnew
    out=(h@Wo["w"]+bo["w"])[:,0]
    return (out,h,cc) if cache else out

t0=time.time(); t=0
for ep in range(14):
    perm=g.permutation(len(Xtr))
    for s in range(0,len(Xtr),512):
        bi=perm[s:s+512]; X=Xtr[bi]; y=ytr[bi]
        out,hT,cc=gru_fwd(X,cache=True)
        B,T,_=X.shape
        d=(out-y)*(2/B)
        gWo=hT.T@d[:,None]; gbo=np.array([d.sum()])
        dh=d[:,None]@Wo["w"].T
        gWz=np.zeros_like(Wz["w"]); gWr=np.zeros_like(Wr["w"]); gWh=np.zeros_like(Wh["w"])
        gbz=np.zeros(HID); gbr=np.zeros(HID); gbh=np.zeros(HID)
        for t_ in reversed(range(T)):
            xt,hprev,xh,zt,rt,xhr,ht=cc[t_]
            dzt=dh*(ht-hprev); dht=dh*zt; dhprev=dh*(1-zt)
            dtanh=dht*(1-ht**2)
            gWh+=xhr.T@dtanh; gbh+=dtanh.sum(0)
            dxhr=dtanh@Wh["w"].T
            drt=dxhr[:,F:]*hprev
            dhprev+=dxhr[:,F:]*rt
            dz=dzt*zt*(1-zt); dr=drt*rt*(1-rt)
            gWz+=xh.T@dz; gbz+=dz.sum(0)
            gWr+=xh.T@dr; gbr+=dr.sum(0)
            dhprev+=dz@Wz["w"].T[:,F:]+dr@Wr["w"].T[:,F:]
            dh=dhprev
        t+=1
        for st,gr in [(Wz,gWz),(Wr,gWr),(Wh,gWh),(bz,gbz),(br,gbr),
                       (bh,gbh),(Wo,gWo),(bo,gbo)]:
            np.clip(gr,-5,5,out=gr); adam_step(st,gr,3e-3,t)
pred=gru_fwd(Xte)*ys+ym
results["M4_gru"]=metrics(pred,Yte)
print(f"M4 gru         : {results['M4_gru']}  ({time.time()-t0:.1f}s)")

# --- Save weights of the best model + comparison ------------------------
order=sorted(results,key=lambda k:results[k]["rmse"])
best=order[0]
print(f"\nRanking by test RMSE: {order}\nBEST: {best}")

np.savez(os.path.join(D,"gru_weights.npz"),
    Wz=Wz["w"],Wr=Wr["w"],Wh=Wh["w"],bz=bz["w"],br=br["w"],bh=bh["w"],
    Wo=Wo["w"],bo=bo["w"],HID=HID,F=F,ym=ym,ys=ys)
gru_params=sum(v.size for v in [Wz["w"],Wr["w"],Wh["w"],bz["w"],br["w"],
                                bh["w"],Wo["w"],bo["w"]])
json.dump(dict(results=results,ranking=order,best=best,
    gru_params=int(gru_params),gru_hidden=HID,n_features=int(F),window=WIN),
    open(os.path.join(D,"model_results.json"),"w"),indent=2)

fig,ax=plt.subplots(1,2,figsize=(13,5))
names=list(results); rmses=[results[n]["rmse"] for n in names]
cols=["#95a5a6","#3498db","#e67e22","#c0392b"]
ax[0].bar(names,rmses,color=cols)
ax[0].set_title("Test RMSE by model (lower = better)",fontsize=10)
ax[0].set_ylabel("RMSE (deg C)")
for i,v in enumerate(rmses): ax[0].text(i,v,f"{v:.2f}",ha="center",va="bottom")
gp_=gru_fwd(Xte)*ys+ym
sl=slice(0,400)
ax[1].plot(Yte[sl],color="#2c3e50",lw=1.6,label="actual coolant temp")
ax[1].plot(gp_[sl],color="#c0392b",lw=1.2,label="GRU forecast (+30s)")
ax[1].set_title("GRU virtual-sensor forecast vs actual (test drive)",fontsize=10)
ax[1].set_xlabel("test window"); ax[1].set_ylabel("coolant temp (C)")
ax[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(D,"fig_model_comparison.png"),dpi=110)
print("Saved gru_weights.npz, model_results.json, fig_model_comparison.png")
