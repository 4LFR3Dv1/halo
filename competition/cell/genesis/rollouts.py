"""Collect autonomous proposals from the Cell Hereditary maintenance checkpoint."""
import os
from pathlib import Path

from network import Network,checked
from maintenance_train import sample
from train import read


def run():
    net=Network(os.environ["CELL_MODEL"],os.environ["CELL_ARM"])
    if net.family is not None:
        ck=read("descendant.json")
        root=Path("/cell/next")/ck["prefix"]
        net.restore(checked(root/"maintenance.safetensors",ck["weights"]))
        router=checked(root/"maintenance-router.safetensors",ck["router"])
        for i,f in net.family.items():
            f.coef=router[f"{i}.coef"].cuda()
            f.bias=router[f"{i}.bias"].cuda()
    with net.active():
        k=int(os.environ.get("CELL_SHARD",0))
        n=int(os.environ.get("CELL_SHARD_COUNT",1))
        phase=os.environ.get("CELL_PHASE")
        if phase in ("bounded","bounded-extension"):
            sample(net,read(phase+"-prompts.json")[k::n],"bounded")
        else:
            sample(net,read("self-prompts.json")[k::n],"self")
            sample(net,read("extended-prompts.json")[k::n],"extended")


if __name__=="__main__":
    run()
