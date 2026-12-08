#!/usr/bin/env python3
"""Print default branch and latest commits for upstream repos (helper for choosing pins)."""
import json
import sys
import urllib.request

API = "https://api.github.com/repos/"

for repo in sys.argv[1:] or ["OHF-Voice/micro-wake-word", "rhasspy/piper-sample-generator"]:
    d = json.load(urllib.request.urlopen(API + repo))
    print(repo, d["default_branch"], "archived=", d.get("archived"), "pushed", d["pushed_at"])
    for c in json.load(urllib.request.urlopen(API + repo + "/commits?per_page=3")):
        print("  ", c["sha"], c["commit"]["committer"]["date"], c["commit"]["message"].splitlines()[0])
