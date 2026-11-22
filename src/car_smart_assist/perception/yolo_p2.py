"""Native YOLO11n four-scale model construction with explicit pretrained-key transfer."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from car_smart_assist.config.detection import P2_VERSION


def validate_source(model, settings):
    version=getattr(model,"p2_version",None)
    head=model.model[-1]
    if version is not None:
        if version!=P2_VERSION or settings is None or settings["architecture"]!="p2_p5":
            raise ValueError("P2 checkpoint requires the matching P2 recipe")
        baseline=getattr(model,"p2_base_yaml",None)
        if (len(model.model)!=27 or head.nl!=4 or head.f!=[25,16,19,22]
                or not isinstance(baseline,dict) or not baseline.get("head")
                or baseline["head"][-1][0]!=[16,19,22]):
            raise ValueError("P2 checkpoint topology differs from its identity")
    elif head.nl!=3 or len(model.model)!=24 or head.f!=[16,19,22]:
        raise ValueError("Expected the native three-scale YOLO11n starting model")


def validate_inference(model, settings):
    if settings is None and getattr(model, "p2_version", None) is None:
        return
    if settings is None:
        raise ValueError("P2 prediction requires explicit tiny_obstacle settings")
    expected=4 if settings["architecture"]=="p2_p5" else 3
    if model is None or model.model[-1].nl!=expected:
        raise ValueError("Prediction architecture differs from the requested recipe")
    validate_source(model,settings)


def transfer_p2(target, source):
    if target.model[-1].nc!=9 or source.names!=target.names:
        raise ValueError("P2 transfer requires identical nine-class identities")
    if len(target.model)!=27 or target.model[-1].f!=[25,16,19,22]:
        raise ValueError("Unexpected target P2 topology")
    old=source.float().state_dict()
    current=target.state_dict()
    if getattr(source,"p2_version",None)==P2_VERSION:
        target.load_state_dict(old,strict=True)
        return {"source_scales":4,"shared_entries":len(old),"new_neck_entries":0,"p2_head":"restored"}
    mapping={}
    for key,value in old.items():
        if key.startswith("model.23.cv2.") or key.startswith("model.23.cv3."):
            pieces=key.split(".")
            pieces[1]="26";pieces[3]=str(int(pieces[3])+1)
            dest=".".join(pieces)
        elif key.startswith("model.23."):
            dest=key.replace("model.23.","model.26.",1)
        else:
            dest=key
        if dest not in current or current[dest].shape!=value.shape:
            raise ValueError("Unmapped pretrained tensor: "+key)
        mapping[dest]=value
    cloned=0
    for key,value in current.items():
        if key.startswith(("model.26.cv2.0.","model.26.cv3.0.")):
            prior=key.replace("model.26.cv2.0.","model.23.cv2.0.",1).replace("model.26.cv3.0.","model.23.cv3.0.",1)
            if prior not in old or old[prior].shape!=value.shape:
                raise ValueError("P2/P3 tower channels differ")
            mapping[key]=old[prior]
            cloned+=1
    result=target.load_state_dict(mapping,strict=False)
    if result.unexpected_keys or any(not k.startswith("model.25.") for k in result.missing_keys):
        raise ValueError("P2 transfer left an unexpected uninitialized parameter")
    final=target.state_dict()
    if any(not torch.equal(final[k],value.to(final[k].device)) for k,value in mapping.items()):
        raise ValueError("P2 transferred tensor differs from source")
    return {"source_scales":3,"shared_entries":len(old),"new_neck_entries":len(result.missing_keys),
            "p2_head":"copied_from_pretrained_P3","copied_p2_head_entries":cloned}


def training_class(base, settings):
    if settings is None:
        return base

    class P2Trainer(base):
        def get_model(self,cfg=None,weights=None,verbose=True):
            if weights is None:
                raise ValueError("Matched tiny-obstacle experiments require pretrained weights")
            validate_source(weights,settings)
            baseline_cfg=deepcopy(getattr(weights,"p2_base_yaml",cfg))
            prior_is_p2=getattr(weights,"p2_version",None)==P2_VERSION
            baseline=super().get_model(cfg=baseline_cfg,weights=None if prior_is_p2 else weights,verbose=verbose)
            baseline.names=dict(self.data["names"])
            if settings["architecture"]=="p3_p5":
                return baseline
            root=Path(__file__).resolve().parents[3]
            # Build the common model first so parent RNG advances identically in both arms.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                model=super().get_model(cfg=str(root/"configs/model/yolo11n_p2.yaml"),weights=None,verbose=verbose)
            model.names=dict(self.data["names"])
            self._p2_transfer=transfer_p2(model,weights)
            model.p2_version=P2_VERSION
            model.p2_base_yaml=deepcopy(baseline.yaml)
            return model

        def preprocess_batch(self,batch):
            if not hasattr(self,"_p2_order"):
                self._p2_order=hashlib.sha256()
                self._p2_counts={"images":0,"batches":0,"optimizer_updates":0}
                self.optimizer.register_step_post_hook(self._count_update)
            paths=batch["im_file"]
            self._p2_order.update(json.dumps(list(paths),ensure_ascii=False).encode()+b"\n")
            self._p2_counts["images"]+=len(paths);self._p2_counts["batches"]+=1
            return super().preprocess_batch(batch)

        def _count_update(self,optimizer,args,kwargs):
            self._p2_counts["optimizer_updates"]+=1

        def p2_receipt(self):
            return {**self._p2_counts,"order_sha256":self._p2_order.hexdigest(),
                    "transfer":getattr(self,"_p2_transfer",None),"scope":"this training invocation"}

    return P2Trainer
