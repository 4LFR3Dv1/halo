"""Size candidate expansions using the measured tensors, with one FFN active per admitted family."""
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser()
    p.add_argument("target",type=float,help="Nominal target, in billions of parameters")
    p.add_argument("--new-blocks",type=int,default=4)
    args=p.parse_args()
    m=json.loads((HERE/"manifest.json").read_text())
    parent=m["profiles"]["integrated"]["added_parameters"]
    block=846_023_425
    ffn=3_145_728
    gate=2_049
    baseline=35_000_000_000+parent
    target=round(args.target*1e9)
    remaining=target-baseline-args.new_blocks*block
    if remaining<0 or args.new_blocks<0:
        p.error("Target is below the requested starting architecture")
    copies=(remaining+(ffn+gate)//2)//(ffn+gate)
    layout=[copies//40+int(i<copies%40) for i in range(40)]
    added=args.new_blocks*block+copies*(ffn+gate)
    total=baseline+added
    output={"from_nominal":baseline,"target_nominal":target,"new_decoder_blocks":args.new_blocks,
            "decoder_added_parameters":args.new_blocks*block,"new_ancestral_expert_children":copies,
            "new_experts_per_ancestral_block":layout,"ffn_parameters_per_child":ffn,
            "conditional_router_parameters_per_child":gate,
            "estimated_total":total,
            "bf16_parameter_bytes":2*total,
            "fp32_master_gradient_adam_bytes_if_all_new_weights_train":16*added,
            "new_blocks_gate_at_initialization":0,"new_children_initial_admission":"parent_only",
            "packing":"logical parameter count; physical storage and active FLOPs depend on the runtime"}
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()
