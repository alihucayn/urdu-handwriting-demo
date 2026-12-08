"""Character error rate and a character-level alignment used for diff highlighting."""
import unicodedata


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return " ".join(s.split())


def align(ref: str, hyp: str):
    """Levenshtein alignment. Returns (distance, ops) where ops is a list of
    (op, ref_char, hyp_char) with op in {"eq", "sub", "del", "ins"}.
    "del" = character in ref missing from hyp, "ins" = extra character in hyp."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("eq" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return d[n][m], ops


def _group(ops, side):
    """Merge consecutive ops of the same class into runs (fewer spans = better
    Nastaliq shaping in the browser)."""
    runs = []
    for op, r, h in ops:
        ch = r if side == "ref" else h
        if not ch:
            continue
        # spacing differences are not scored (see compare), so don't paint them red
        kind = "ok" if op == "eq" or (op in ("ins", "del") and ch == " ") else "bad"
        if runs and runs[-1]["kind"] == kind:
            runs[-1]["text"] += ch
        else:
            runs.append({"kind": kind, "text": ch})
    return runs


def compare(ref: str, hyp: str):
    """CER is scored on characters with spaces removed (handwritten Urdu word spacing is
    ambiguous; same convention as the paper). The diff runs are aligned on the full strings
    so the UI keeps word boundaries."""
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    _, ops = align(ref_n, hyp_n)
    r_ns, h_ns = ref_n.replace(" ", ""), hyp_n.replace(" ", "")
    dist, _ = align(r_ns, h_ns)
    cer = dist / max(1, len(r_ns))
    return {
        "cer": round(cer, 4),
        "errors": dist,
        "ref_len": len(r_ns),
        "hyp_runs": _group(ops, "hyp"),
        "ref_runs": _group(ops, "ref"),
    }
