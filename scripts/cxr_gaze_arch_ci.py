"""Paired patient-bootstrap CIs (1,000 resamples) between gaze read-out variants on the two test sets: Full (NB5L) vs
CLS (NB5); macro AUROC and macro AUPRC over groups with positives.
Writes artifacts/cxr_gaze/s9/arch_ci.json."""
import importlib.util, json, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("s2", ROOT/"scripts/cxr_gaze_s2.py"); s2=importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
from sklearn.metrics import average_precision_score
G=s2.groups(); O=s2.OUT
res={}
for st in ("reflacx_test","egd_cxr"):
    d=dict(np.load(O/"test"/f"rows_{st}.npz")); Y=d["y"][:,G]
    P={"Full":np.load(O/"s6"/f"pred_{st}_NB5L.npy"),"CLS":np.load(O/"s5"/f"pred_{st}_NB5.npy"),"NoGaze":np.load(O/"s5"/f"pred_{st}_NA5.npy")}
    def mac(p,r=slice(None),ap=False):
        v=[]
        for j in range(len(G)):
            y=Y[r,j]
            if y.min()==y.max(): continue
            v.append(average_precision_score(y,p[r,j]) if ap else s2.auroc(y,p[r,j]))
        return float(np.mean(v))
    subj=d["subject"]; us=np.unique(subj); idx={s:np.flatnonzero(subj==s) for s in us}
    rng=np.random.default_rng(20261123); draws=[np.concatenate([idx[s] for s in us[rng.integers(0,len(us),len(us))]]) for _ in range(1000)]
    for a,b in (("Full","CLS"),):
        for ap in (False,True):
            dd=[mac(P[a],r,ap)-mac(P[b],r,ap) for r in draws]
            ci=[float(x) for x in np.percentile(dd,[2.5,97.5])]
            res.setdefault(st,{})[f"{a}-{b}_{'AUPRC' if ap else 'AUROC'}"]={"diff":mac(P[a],ap=ap)-mac(P[b],ap=ap),"ci95":ci}
            print(st, f"{a}-{b}", "AUPRC" if ap else "AUROC", round(mac(P[a],ap=ap)-mac(P[b],ap=ap),4), np.round(ci,4), flush=True)
(O/"s9"/"arch_ci.json").write_text(json.dumps(res,indent=1)+"\n")
