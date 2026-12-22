"""Item 28: per item, the reserve (reply + instructions, tokens) above which the declared 65536
window clips its summary input, on the counted path (3.48 chars/token) and the estimate path
(the code's 3.15 chars/token, used only while /tokenize is down). Reads the exact pass's JSON
(argv[1]).
"""

import json
import sys

W1 = 65_536
data = json.load(open(sys.argv[1]))
rows = [r for r in data["rows"] if r["kind"] == "transcript" and r["variant"] in ("adfree", "raw")]
out = sorted(
    (
        (
            W1 - int(r["chars"] / 3.48),
            W1 - int(r["chars"] / 3.15),
            r["item"],
            r["variant"],
            r["chars"],
        )
        for r in rows
    ),
)
print("lowest reserve that clips (counted, estimate), item, variant, chars:")
for counted, estimate, item, variant, chars in out[:12]:
    print(f"  counted>{counted} estimate>{estimate} item {item} {variant} {chars}")
for reserve in (4_000, 6_000, 8_000, 10_000):
    c = sorted({i for k, _, i, v, _ in out if k < reserve and v == "adfree"})
    e = sorted({i for _, k, i, v, _ in out if k < reserve and v == "adfree"})
    print(
        f"reserve {reserve}: ad-free items clipped at 65536, counted {len(c)} {c}; "
        f"estimate {len(e)} {e}"
    )
