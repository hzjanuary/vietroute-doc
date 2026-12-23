"""V4 safe NumPy/JSON inference plus deterministic line-segment consistency."""
from portable_route_v2 import PortableRouter
from pathlib import Path
import json
import numpy as np

def split_pairs(text):
    lines=[s for s in text.splitlines() if s.strip()]
    if len(lines)<2:return []
    candidates=[]
    for i in range(1,len(lines)):
        a="\n".join(lines[:i]);b="\n".join(lines[i:])
        if min(len(a),len(b))>=45:candidates.append((a,b))
    a="\n".join(lines[::2]);b="\n".join(lines[1::2])
    if min(len(a),len(b))>=45:candidates.append((a,b))
    if len(candidates)>7:
        inds=np.linspace(0,len(candidates)-1,7).round().astype(int)
        candidates=[candidates[i] for i in sorted(set(inds))]
    return candidates
class PortableRouterV4(PortableRouter):
    def __init__(self,directory):
        directory=Path(directory);self.meta=json.loads((directory/"metadata.json").read_text())
        if self.meta["schema"]!="vietroute-lexical-segment-v1":raise ValueError("Unsupported artifact schema")
        with np.load(directory/"weights.npz",allow_pickle=False) as d:self.arrays={k:d[k] for k in d.files}
        self.heads=self.meta["heads"];self.threshold=self.meta["threshold"]
    def predict(self,text):
        p=self._head_scores(text,"known")
        m=self._head_scores(text,"mixed")
        o=self._head_scores(text,"ood")
        order=np.argsort(p);conf=float(p[order[-1]]);margin=conf-float(p[order[-2]])
        mix=float(m[self.heads["mixed"]["classes"].index("mixed")]);ood=float(o[self.heads["ood"]["classes"].index("ood")])
        segment=0.
        for a,b in split_pairs(text):
            pa=self._head_scores(a,"known");pb=self._head_scores(b,"known")
            ia=int(pa.argmax());ib=int(pb.argmax())
            if ia!=ib:segment=max(segment,float(min(pa[ia],pb[ib])))
        t=self.threshold
        keep=bool(conf>=t["confidence"] and margin>=t["margin"] and mix<=t["mixed_max"] and ood<=t["ood_max"] and segment<=t["segment_max"])
        return {"suggested_label":self.heads["known"]["classes"][int(order[-1])],"accepted":keep,
                "confidence":conf,"margin":margin,"mixed_probability":mix,"ood_probability":ood,
                "segment_disagreement":segment,"probabilities":dict(zip(self.heads["known"]["classes"],map(float,p)))}
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("artifact");p.add_argument("text");q=p.parse_args()
    print(json.dumps(PortableRouterV4(q.artifact).predict(q.text),ensure_ascii=False,indent=2))
