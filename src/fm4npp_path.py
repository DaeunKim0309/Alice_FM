"""Puts the FM4NPP code (github.com/FM4NPP/PP_collision, pinned commit, cloned by ./run.sh setup) on sys.path.
Location: $FM4NPP_DIR, default <repo>/third_party/PP_collision."""
import os, sys

FM4NPP = os.environ.get('FM4NPP_DIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'PP_collision')
if not os.path.isdir(os.path.join(FM4NPP, 'train', 'downstream')):
    raise ImportError(f'FM4NPP code (PP_collision) not found at {FM4NPP}; run ./run.sh setup or set FM4NPP_DIR')
for p in (FM4NPP, os.path.join(FM4NPP, 'train', 'downstream')):
    if p not in sys.path: sys.path.insert(0, p)
