"""Three-head safe NumPy/JSON inference; no sklearn or executable serialization."""
from portable_route_v2 import PortableRouter
import json
from pathlib import Path
import numpy as np

class PortableRouterV3(PortableRouter):
    def __init__(self,directory):
        directory=Path(directory);self.meta=json.loads((directory/"metadata.json").read_text())
        if self.meta["schema"]!="vietroute-lexical-triple-v1":raise ValueError("Unsupported artifact schema")
        with np.load(directory/"weights.npz",allow_pickle=False) as d:self.arrays={k:d[k] for k in d.files}
        self.heads=self.meta["heads"];self.threshold=self.meta["threshold"]
    def predict(self,text):
        p=self._head_scores(text,"known")
        m=self._head_scores(text,"mixed")
        o=self._head_scores(text,"ood")
        order=np.argsort(p);c=float(p[order[-1]]);g=c-float(p[order[-2]])
        mix=float(m[self.heads["mixed"]["classes"].index("mixed")])
        ood=float(o[self.heads["ood"]["classes"].index("ood")])
        t=self.threshold
        return {"suggested_label":self.heads["known"]["classes"][int(order[-1])],
                "accepted":bool(c>=t["confidence"] and g>=t["margin"] and mix<=t["mixed_max"] and ood<=t["ood_max"]),
                "confidence":c,"margin":g,"mixed_probability":mix,"ood_probability":ood,
                "probabilities":dict(zip(self.heads["known"]["classes"],map(float,p)))}
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("artifact");ap.add_argument("text");args=ap.parse_args()
    print(json.dumps(PortableRouterV3(args.artifact).predict(args.text),ensure_ascii=False,indent=2))
