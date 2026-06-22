"""Make the repo-root modules importable.

flatsky / tools / inpaint are top-level modules imported by absolute name
(e.g. ``import flatsky`` inside ``inpaint.py``), not a package, so the repo
root has to be on sys.path for the test session.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
