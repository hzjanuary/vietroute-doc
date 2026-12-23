"""Safe NumPy/JSON inference loader for frozen lexical_dual CPU candidate.

No sklearn, pickle or joblib import. This supports specifically the two
exported linear heads (char/word TF-IDF, logistic regression).
"""
import json, math, re
from collections import Counter
from pathlib import Path
import numpy as np

class PortableRouter:
    def __init__(self, directory):
        directory=Path(directory)
        self.meta=json.loads((directory/"metadata.json").read_text())
        if self.meta["schema"]!="vietroute-lexical-dual-v1":
            raise ValueError("Unsupported artifact schema")
        with np.load(directory/"weights.npz",allow_pickle=False) as data:
            self.arrays={k:data[k] for k in data.files}
        self.heads=self.meta["heads"]
        self.threshold=self.meta["threshold"]
    def _features(self,text,head,kind):
        spec=self.heads[head]["features"][kind]
        prefix=f"{head}_{kind}"
        text=text.lower()
        if kind=="char":
            text=re.sub(r"\s\s+"," ",text)
            units=(text[i:i+n] for n in range(2,6) for i in range(max(0,len(text)-n+1)))
        elif kind=="word":
            words=re.findall(r"(?u)\b\w\w+\b",text)
            units=(" ".join(words[i:i+n]) for n in range(1,4) for i in range(max(0,len(words)-n+1)))
        else:raise ValueError(kind)
        vocab=spec["vocab"]
        counts=Counter(vocab[x] for x in units if x in vocab)
        if not counts:return [],np.empty(0,dtype=np.float64)
        idx=np.array(list(counts),dtype=np.int64)
        vals=np.asarray([1.+math.log(counts[i]) for i in idx])*self.arrays[prefix+"_idf"][idx]
        norm=np.linalg.norm(vals)
        if norm:vals=vals/norm
        return idx,vals*spec["weight"]
    def _head_scores(self,text,head):
        co=self.arrays[head+"_coef"]; logits=self.arrays[head+"_intercept"].copy()
        offset=0
        for k in ("char","word"):
            ix,val=self._features(text,head,k)
            if len(ix):logits=logits+co[:,np.asarray(ix)+offset]@val
            offset+=self.heads[head]["features"][k]["count"]
        if self.heads[head]["binary"]:
            # sklearn binary LogisticRegression stores one logit (class 1).
            z=float(logits[0]);p=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
            return np.array([1-p,p])
        z=logits-logits.max();p=np.exp(z);return p/p.sum()
    def predict(self,text):
        p=self._head_scores(text,"known")
        u=self._head_scores(text,"gate")
        order=np.argsort(p);conf=float(p[order[-1]]);margin=conf-float(p[order[-2]])
        cls=self.heads["known"]["classes"][int(order[-1])]
        unknown=float(u[self.heads["gate"]["classes"].index("unknown")])
        t=self.threshold
        accept=bool(conf>=t["confidence"] and margin>=t["margin"] and unknown<=t["unknown_max"])
        return {"suggested_label":cls,"accepted":accept,"confidence":conf,"margin":margin,
                "unknown_probability":unknown,"probabilities":dict(zip(self.heads["known"]["classes"],map(float,p)))}

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("artifact")
    ap.add_argument("text")
    args=ap.parse_args()
    print(json.dumps(PortableRouter(args.artifact).predict(args.text),ensure_ascii=False,indent=2))
