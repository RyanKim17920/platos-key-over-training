"""LRE (Hernandez et al. 2023) factual relations -> Fact list; subject-level splits."""
import json, glob, os, random
from dataclasses import dataclass, asdict
from . import ROOT

# LRE data: git clone https://github.com/evandez/relations $PLATO_ROOT/relations
LRE_DIR = os.environ.get("PLATO_LRE_DIR", os.path.join(ROOT, "relations", "data", "factual"))


@dataclass
class Fact:
    id: int
    relation: str
    subject: str
    answer: str
    prompt: str
    sub_start: int  # char span of subject in prompt
    sub_end: int


def load_facts(lre_dir=LRE_DIR, min_samples=15):
    facts = []
    for f in sorted(glob.glob(os.path.join(lre_dir, "*.json"))):
        d = json.load(open(f))
        rel = d["name"] if "name" in d else os.path.basename(f)[:-5]
        rel = os.path.basename(f)[:-5]
        tmpl = d["prompt_templates"][0]
        if "{}" not in tmpl or len(d["samples"]) < min_samples:
            continue
        a = tmpl.index("{}")
        seen = set()
        for s in d["samples"]:
            sub, ans = s["subject"].strip(), s["object"].strip()
            if sub in seen or not sub or not ans:
                continue
            seen.add(sub)
            facts.append(Fact(len(facts), rel, sub, ans, tmpl.format(sub), a, a + len(sub)))
    return facts


def split_by_subject(facts, fracs=(0.6, 0.2, 0.2), seed=0):
    """Deterministic split by subject string (a subject never straddles splits)."""
    subs = sorted({f.subject for f in facts})
    random.Random(seed).shuffle(subs)
    n = len(subs)
    a, b = int(fracs[0] * n), int((fracs[0] + fracs[1]) * n)
    which = {}
    for i, s in enumerate(subs):
        which[s] = 0 if i < a else (1 if i < b else 2)
    out = ([], [], [])
    for f in facts:
        out[which[f.subject]].append(f.id)
    return out
