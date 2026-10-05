"""complaint-intelligence: file each 311 report under a topic by keyword, then find places where one topic is piling up.

Keyword rules, not a language model: the synthetic reports use a small phrase bank, and rules are easy to audit.
Clusters are DBSCAN over the last 90 days of one topic: at least MIN_REPORTS within EPS_M metres of each other.
"""
import numpy as np
from sklearn.cluster import DBSCAN

VERSION = "complaint-rules-dbscan-1.0.0"
EPS_M, MIN_REPORTS, WINDOW_DAYS = 110.0, 6, 90
KEYWORDS = [("water_leak", ("leak", "water bubbling", "water pressure", "wet patch", "water coming", "water main")), ("pothole", ("pothole", "road surface", "hole near")),
            ("streetlight", ("street light", "lamp", "light flickering")), ("flooding", ("flood", "standing water", "drain")), ("signal", ("signal",))]


def classify(text):
    t = text.lower()
    for topic, words in KEYWORDS:
        if any(w in t for w in words):
            return topic
    return "other"


def cluster(x, y):
    """-> label per point (-1 = not in a cluster)."""
    if len(x) < MIN_REPORTS:
        return np.full(len(x), -1)
    return DBSCAN(eps=EPS_M, min_samples=MIN_REPORTS).fit(np.column_stack([x, y])).labels_
