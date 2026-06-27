"""Stage 1: data preparation for the virtual coolant-temp sensor.
Reads the KIT Automotive OBD-II Dataset, cleans + resamples each drive to 1 Hz,
builds supervised forecasting windows, splits by drive, standardizes.

Paths are relative/configurable so the script is portable:
  RAW  -- folder of raw OBD-II *.csv drives (set OBD_RAW env var, or edit below).
  OUT  -- output folder for the cleaned dataset (default: ./data).
Download the KIT OBD-II dataset and point RAW at it. See README.
"""
import os, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = os.environ.get("OBD_RAW", "OBD-II-Dataset")  # folder of raw *.csv drives
OUT = os.environ.get("VSENSOR_OUT", "data")        # cleaned-dataset output dir
os.makedirs(OUT, exist_ok=True)

COLMAP = {"Time":"time","Engine Coolant Temperature":"coolant_temp",
 "Intake Manifold Absolute Pressure":"map_kpa","Engine RPM":"rpm",
 "Vehicle Speed Sensor":"speed","Intake Air Temperature":"intake_temp",
 "Air Flow Rate from Mass Flow Sensor":"maf","Absolute Throttle Position":"throttle",
 "Ambient Air Temperature":"ambient_temp","Accelerator Pedal Position D":"pedal_d",
 "Accelerator Pedal Position E":"pedal_e"}
def canon(c):
    b=c.split("[")[0].strip(); return COLMAP.get(b,b.lower().replace(" ","_"))

FEATURES=["rpm","speed","maf","throttle","map_kpa","intake_temp","ambient_temp"]
TARGET="coolant_temp"

def load_drive(path):
    df=pd.read_csv(path,encoding="latin-1")
    df.columns=[canon(c) for c in df.columns]
    if "time" not in df or "coolant_temp" not in df: return None
    t=pd.to_datetime(df["time"],format="%H:%M:%S.%f",errors="coerce")
    df=df.loc[t.notna()].copy()
    df["t"]=(t[t.notna()]-t[t.notna()].iloc[0]).dt.total_seconds().values
    df=df.drop(columns=["time"]).set_index("t").sort_index()
    df=df.apply(pd.to_numeric,errors="coerce")
    df=df[~df.index.duplicated(keep="first")]
    grid=np.arange(0,np.floor(df.index.max())+1,1.0)
    df=df.reindex(df.index.union(grid)).interpolate("index").reindex(grid)
    return df.ffill().bfill()

drives,prof=[],[]
files=sorted(glob.glob(os.path.join(RAW,"*.csv")))
for path in files:
    name=os.path.basename(path)
    try: df=load_drive(path)
    except Exception: df=None
    if df is None: continue
    if any(c not in df.columns for c in FEATURES+[TARGET]): continue
    df=df[FEATURES+[TARGET]].dropna()
    if len(df)<300 or df[TARGET].std()<1.0: continue
    drives.append((name,df))
    prof.append(dict(drive=name,seconds=int(len(df)),
        coolant_min=float(df[TARGET].min()),coolant_max=float(df[TARGET].max()),
        rpm_max=float(df["rpm"].max()),speed_max=float(df["speed"].max())))

print(f"Usable drives: {len(drives)} of {len(files)}")
tot=sum(len(df) for _,df in drives)
print(f"Total 1Hz samples: {tot:,}  (~{tot/3600:.1f} h driving)")

WIN,HZ=60,30
Xs,Ys,did=[],[],[]
for di,(name,df) in enumerate(drives):
    a=df[FEATURES+[TARGET]].to_numpy(np.float32)
    for i in range(len(a)-WIN-HZ):
        Xs.append(a[i:i+WIN]); Ys.append(a[i+WIN+HZ-1,-1]); did.append(di)
X=np.stack(Xs); Y=np.array(Ys,np.float32); did=np.array(did)
print(f"Windows: X={X.shape} Y={Y.shape}")

rng=np.random.default_rng(42)
order=rng.permutation(len(drives))
n_test=max(1,len(drives)//5)
testset=set(order[:n_test].tolist())
is_test=np.array([d in testset for d in did])
Xtr,Ytr=X[~is_test],Y[~is_test]
Xte,Yte=X[is_test],Y[is_test]
print(f"Train: {len(Xtr):,}  Test: {len(Yte):,}  ({n_test} held-out drives)")

fm=Xtr.reshape(-1,X.shape[-1]).mean(0)
fs=Xtr.reshape(-1,X.shape[-1]).std(0)+1e-6
Xtr_n=(Xtr-fm)/fs; Xte_n=(Xte-fm)/fs

np.savez_compressed(os.path.join(OUT,"clean_dataset.npz"),
    Xtr=Xtr_n,Ytr=Ytr,Xte=Xte_n,Yte=Yte,feat_mean=fm,feat_std=fs,
    features=np.array(FEATURES+[TARGET]),win=WIN,horizon=HZ)
json.dump(dict(n_files=len(files),n_usable_drives=len(drives),total_samples=tot,
    window_s=WIN,horizon_s=HZ,n_train=int(len(Xtr)),n_test=int(len(Xte)),
    features=FEATURES,target=TARGET,drives=prof),
    open(os.path.join(OUT,"profile.json"),"w"),indent=2)

fig,ax=plt.subplots(2,2,figsize=(12,8))
n0,d0=drives[0]
ax[0,0].plot(d0[TARGET].to_numpy()[:1800],color="#c0392b")
ax[0,0].set_title(f"Coolant warm-up - one drive\n{n0}",fontsize=9)
ax[0,0].set_xlabel("seconds"); ax[0,0].set_ylabel("coolant temp (C)")
ax[0,1].plot(d0["rpm"].to_numpy()[:1800],color="#2980b9",lw=.8)
ax[0,1].set_title("Engine RPM - same drive",fontsize=9)
ax[0,1].set_xlabel("seconds"); ax[0,1].set_ylabel("RPM")
allc=np.concatenate([df[TARGET].to_numpy() for _,df in drives])
ax[1,0].hist(allc,bins=50,color="#27ae60")
ax[1,0].set_title("Coolant temp distribution - all drives",fontsize=9)
ax[1,0].set_xlabel("coolant temp (C)"); ax[1,0].set_ylabel("count")
ax[1,1].plot(d0["speed"].to_numpy()[:1800],color="#8e44ad",lw=.8,label="speed")
ax[1,1].plot(d0["throttle"].to_numpy()[:1800],color="#e67e22",lw=.8,label="throttle")
ax[1,1].set_title("Speed & throttle - same drive",fontsize=9)
ax[1,1].set_xlabel("seconds"); ax[1,1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT,"fig_dataset_overview.png"),dpi=110)
print("Saved clean_dataset.npz, profile.json, fig_dataset_overview.png")
