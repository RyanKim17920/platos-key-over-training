"""Plato's-key replication: cross-model transfer of subject keys via orthogonal Procrustes."""
import os

# Root for caches, run outputs and the LRE data. Default: <repo>/work (git-ignored); override with PLATO_ROOT.
ROOT = os.environ.get("PLATO_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work"))
