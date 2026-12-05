import argparse, json
from .core import stage_keys, run_pair

def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("keys"); k.add_argument("model")
    r = sp.add_parser("pair"); r.add_argument("donor"); r.add_argument("recipient")
    r.add_argument("--tag", default="phase0"); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-sweep-pairs", type=int, default=500)
    a = p.parse_args()
    if a.cmd == "keys": stage_keys(a.model)
    else: run_pair(a.donor, a.recipient, seed=a.seed, tag=a.tag, max_sweep_pairs=a.max_sweep_pairs)

if __name__ == "__main__":
    main()
