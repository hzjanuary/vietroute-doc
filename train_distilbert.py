"""Frozen-protocol, supervised Vietnamese document classification with LoRA.

Run from a GPU Colab runtime. No code here reads or uploads HF credentials.
A dependency-light --data-smoke mode checks the protocol without loading a model.
"""
import argparse
import hashlib
import json
import math
import pathlib
import random
import time
from collections import Counter

HERE=pathlib.Path(__file__).resolve().parent
BASE="distilbert/distilbert-base-multilingual-cased"
REV="45c032ab32cc946ad88a166f7cb282f58c753c2e"
LABELS=("exam","answer_key","lecture","form","table","prose","unknown")
SEED=62419
EPOCHS=2
BATCH=16
MAX_LEN=192
LR=2e-4
WALL_LIMIT_SECONDS=35*60
TRAIN_CUTOFF_SECONDS=27*60

def verify_freeze():
    for line in (HERE/"blind-freeze.sha256").read_text().splitlines():
        h,p=line.split(maxsplit=1)
        if hashlib.sha256((HERE/p).read_bytes()).hexdigest()!=h:
            raise RuntimeError(f"Frozen protocol hash changed: {p}")
    # Also verify this experiment's own frozen recipe when provided.
    if (HERE/"transformer-freeze.sha256").exists():
        for line in (HERE/"transformer-freeze.sha256").read_text().splitlines():
            h,p=line.split(maxsplit=1)
            if hashlib.sha256((HERE/p).read_bytes()).hexdigest()!=h:
                raise RuntimeError(f"Transformer recipe hash changed: {p}")

def training_data():
    # Existing synthetic generators only. No blind corpus import or loading here.
    from pilot import dataset,stress
    from improved import unknowns
    tr=dataset("train"); va=dataset("validation")
    u_tr=unknowns("train",tr);u_va=unknowns("validation",va)
    assert not set(r[1] for r in tr)&set(r[1] for r in va)
    assert not set(u_tr)&set(u_va)
    assert not (set(r[1] for r in tr)|set(u_tr)) & (set(r[1] for r in va)|set(u_va))
    train=[]
    for i,r in enumerate(tr):
        # Pre-declared paired corruption on 1/3 known training rows only.
        train.append((stress(r[1],SEED+i) if i%3==0 else r[1],r[0]))
    for i,s in enumerate(u_tr):
        train.append((stress(s,SEED+len(tr)+i) if i%3==0 else s,"unknown"))
    # All validation known pages stressed to match prior validation protocol.
    valid=[(stress(r[1],i),r[0]) for i,r in enumerate(va)]+[(s,"unknown") for s in u_va]
    assert not set(x for x,_ in train)&set(x for x,_ in valid)
    return train,valid

def preflight():
    from huggingface_hub import HfApi
    meta=HfApi().model_info(BASE,revision=REV,token=False)
    if meta.sha!=REV or not meta.card_data or meta.card_data.license!="apache-2.0":
        raise RuntimeError("Expected frozen SHA and Apache-2.0 license were not verified.")
    if "model.safetensors" not in [x.rfilename for x in meta.siblings]:
        raise RuntimeError("Frozen official base lacks expected safetensors.")
    print("Verified pinned revision, Apache-2.0, official model.safetensors.",flush=True)

def calibration(prob,y):
    import numpy as np
    scores=prob[:,:6]; order=np.argsort(scores,axis=1)
    high=scores.max(axis=1)
    margin=high-np.take_along_axis(scores,order[:,-2:-1],axis=1).ravel()
    pred=order[:,-1]
    unknown=prob.argmax(axis=1)==6
    known_y=y<6
    candidates=[]
    for conf in np.linspace(0,.90,19):
        for gap in np.linspace(0,.70,15):
            keep=(high>=conf)&(margin>=gap)&~unknown
            cov=float(keep[known_y].mean())
            accepted=keep&known_y
            acc=float((pred[accepted]==y[accepted]).mean()) if accepted.any() else 0.
            rej=float((~keep[~known_y]).mean())
            utility=cov*acc+.75*rej-(1-acc)*cov
            candidates.append({"confidence":float(conf),"margin":float(gap),"coverage":cov,
                               "accepted_accuracy":acc,"unknown_rejection":rej,"utility":utility})
    feasible=[c for c in candidates if c["coverage"]>=.75 and c["unknown_rejection"]>=.70]
    fallback=[c for c in candidates if c["coverage"]>=.75]
    chosen=max(feasible or fallback or candidates,key=lambda c:c["utility"])
    return chosen,[max([c for c in candidates if c["coverage"]>=k],key=lambda c:c["utility"],default=None)
                   for k in (.50,.75,.90)],bool(feasible)

def metrics(prob,labels,threshold):
    import numpy as np
    from sklearn.metrics import f1_score,classification_report,confusion_matrix
    known=np.asarray(prob)[:,:6]
    order=np.argsort(known,axis=1)
    pred=order[:,-1]
    conf=known.max(axis=1)
    margin=conf-np.take_along_axis(known,order[:,-2:-1],axis=1).ravel()
    keep=(conf>=threshold["confidence"])&(margin>=threshold["margin"])&(prob.argmax(axis=1)!=6)
    if labels is None:
        return {"n":len(prob),"rejection":float((~keep).mean())}
    y=np.asarray(labels)
    return {"n":len(y),"forced_known_macro_f1":float(f1_score(y,pred,labels=list(range(6)),average="macro",zero_division=0)),
            "coverage":float(keep.mean()),"accepted_accuracy":float((pred[keep]==y[keep]).mean()) if keep.any() else None,
            "accepted_correct_rate":float((keep&(pred==y)).mean()),
            "report":classification_report(y,pred,labels=list(range(6)),target_names=LABELS[:6],output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(y,pred,labels=list(range(6))).tolist()}

def data_smoke():
    import numpy as np
    tr,va=training_data()
    print("train/validation",len(tr),len(va),Counter(y for _,y in tr),Counter(y for _,y in va))
    # Test threshold algorithm with fixed miniature probability data, not model predictions.
    y=np.array([0,1,2,3,4,5,6,6])
    p=np.full((8,7),.01);p[np.arange(8),y]=.94
    selected,_,feasible=calibration(p,y)
    assert feasible and selected["coverage"]==1 and selected["unknown_rejection"]==1
    assert metrics(p[:6],y[:6],selected)["forced_known_macro_f1"]==1
    assert metrics(p[6:],None,selected)["rejection"]==1
    print("CPU data/protocol smoke PASS.")

def run(output):
    import numpy as np
    import torch
    import transformers
    import peft
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding
    from peft import LoraConfig, TaskType, get_peft_model
    from pilot import stress
    start=time.monotonic()
    torch.manual_seed(SEED); random.seed(SEED);np.random.seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("Use --data-smoke for CPU; this bounded training recipe requires a Colab GPU.")
    device=torch.device("cuda")
    print("GPU:",torch.cuda.get_device_name(0),flush=True)
    preflight()
    train,valid=training_data()
    tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False,token=False)
    def collate(examples):
        inputs=tok([x[0] for x in examples],max_length=MAX_LEN,padding=True,truncation=True,
                   pad_to_multiple_of=8,return_tensors="pt")
        if examples[0][1] is not None: inputs["labels"]=torch.tensor([LABELS.index(x[1]) for x in examples],dtype=torch.long)
        return inputs
    model=AutoModelForSequenceClassification.from_pretrained(BASE,revision=REV,num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),label2id={s:i for i,s in enumerate(LABELS)},
        use_safetensors=True,trust_remote_code=False,token=False)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.SEQ_CLS,r=8,lora_alpha=16,lora_dropout=.05,
        target_modules=["q_lin","v_lin"],modules_to_save=["pre_classifier","classifier"],bias="none"))
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    if not all(any(t in n for n in names) for t in ("lora_A","lora_B","pre_classifier","classifier")):
        raise RuntimeError("LoRA or trainable classification head is missing.")
    model.to(device)
    # Full fp32 model tensors + autocast for numerical stability on T4.
    grad_scaler=torch.amp.GradScaler("cuda")
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=.01)
    gen=torch.Generator().manual_seed(SEED)
    loader=DataLoader(train,batch_size=BATCH,shuffle=True,generator=gen,collate_fn=collate)
    total=len(loader)*EPOCHS
    schedule=transformers.get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,total//10),num_training_steps=total)
    output.mkdir(parents=True,exist_ok=False)
    metadata={"base":BASE,"base_revision":REV,"license_base":"apache-2.0","labels":LABELS,
              "seed":SEED,"epochs":EPOCHS,"batch":BATCH,"max_length":MAX_LEN,"lr":LR,"steps_expected":total,
              "torch":torch.__version__,"transformers":transformers.__version__,"peft":peft.__version__,
              "training_counts":dict(Counter(y for _,y in train)),"validation_counts":dict(Counter(y for _,y in valid)),
              "gpu":torch.cuda.get_device_name(0),"trainable_parameter_count":sum(p.numel() for p in model.parameters() if p.requires_grad),
              "total_parameter_count":sum(p.numel() for p in model.parameters()),"complete":False}
    def checkpoint(step,complete):
        d=output/("adapter" if complete else "partial_adapter")
        model.save_pretrained(d,safe_serialization=True)
        tok.save_pretrained(d)
        from safetensors import safe_open
        with safe_open(str(d/"adapter_model.safetensors"),framework="pt",device="cpu") as f:
            keys=list(f.keys())
        if not all(any(t in k for k in keys) for t in ("lora_A","lora_B","pre_classifier","classifier")):
            raise RuntimeError("Saved adapter missing trainable classification head.")
        metadata.update(steps_completed=step,complete=complete,elapsed_seconds=time.monotonic()-start,
                        adapter_safetensors_bytes=(d/"adapter_model.safetensors").stat().st_size)
        (output/"training.json").write_text(json.dumps(metadata,indent=2))
        print("Saved adapter + classification head:",d,flush=True)
    step=0
    model.train()
    for epoch in range(EPOCHS):
        for batch in loader:
            if time.monotonic()-start>TRAIN_CUTOFF_SECONDS:
                checkpoint(step,False)
                raise TimeoutError("Training cutoff; partial adapter saved, no blind evaluation.")
            batch={k:v.to(device) for k,v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                loss=model(**batch).loss
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            grad_scaler.step(opt);grad_scaler.update();schedule.step();step+=1
            if step%50==0: print(f"step {step}/{total} loss {loss.item():.4f}",flush=True)
        # Persist a recovery checkpoint at the end of the first epoch only.
        if epoch==0:checkpoint(step,False)
    # Save final adapter/head BEFORE validation and especially blind evaluation.
    checkpoint(step,True)
    def predict(xs):
        model.eval(); batches=[]
        for batch in DataLoader([(x,None) for x in xs],batch_size=32,collate_fn=collate):
            if time.monotonic()-start>WALL_LIMIT_SECONDS:
                raise TimeoutError("Evaluation cutoff; final adapter exists. Do not publish incomplete metrics.")
            with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.float16):
                logits=model(**{k:v.to(device) for k,v in batch.items()}).logits.float()
                batches.append(torch.softmax(logits,dim=1).cpu().numpy())
        return np.concatenate(batches)
    vp=predict([x for x,_ in valid]);vy=np.array([LABELS.index(y) for _,y in valid])
    chosen,frontier,feasible=calibration(vp,vy)
    (output/"threshold.json").write_text(json.dumps({"chosen":chosen,"validation_frontier":frontier,"met_targets":feasible},indent=2))
    print("Validation-selected threshold:",chosen,flush=True)
    # Only now read the already frozen blind holdout; no threshold/model selection follows.
    from blind_corpus import make_blind
    known,unknown,mixed=make_blind()
    from pilot import dataset
    from improved import unknowns
    raw_train=dataset("train");raw_valid=dataset("validation");raw_prior=dataset("test")
    prior={r[1] for r in raw_train+raw_valid+raw_prior}|set(unknowns("train",raw_train))|set(unknowns("validation",raw_valid))
    blind_texts={x for _,x,_ in known}|set(unknown)|set(mixed)
    assert not blind_texts&prior
    assert not blind_texts & set(x for x,_ in train+valid)
    ys=[LABELS.index(y) for y,_,_ in known];xs=[x for _,x,_ in known]
    result={"validation":chosen,"met_validation_targets":feasible,"clean":metrics(predict(xs),ys,chosen),
            "stressed":metrics(predict([stress(s,55551+i) for i,s in enumerate(xs)]),ys,chosen),
            "unknown":metrics(predict(unknown),None,chosen),"unknown_stressed":metrics(predict([stress(s,9991+i) for i,s in enumerate(unknown)]),None,chosen),
            "mixed":metrics(predict(mixed),None,chosen),"mixed_stressed":metrics(predict([stress(s,9991+i) for i,s in enumerate(mixed)]),None,chosen),
            "baseline_reference":json.loads((HERE/"blind-results.json").read_text())["results"],
            "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "elapsed_seconds":time.monotonic()-start,
            "note":"Existing held-out benchmark was previously disclosed for the two baselines. This is a fixed-protocol transformer comparison, not a new blind generalization claim."}
    (output/"metrics.json").write_text(json.dumps(result,indent=2))
    print("Complete frozen benchmark. Results:",output/"metrics.json",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-smoke",action="store_true");p.add_argument("--output",type=pathlib.Path)
    a=p.parse_args()
    verify_freeze()
    if a.data_smoke:data_smoke()
    elif a.output is not None:run(a.output)
    else:p.error("Supply --output for GPU training, or --data-smoke for CPU-only verification.")
