"""
Evaluate the allergy detector and its replies.

    python scripts/eval_allergy.py                          # development set  -> reports/allergy_dev.md
    python scripts/eval_allergy.py --holdout data/allergy_holdout.csv
                                                            # fresh, independently written questions -> reports/allergy_holdout.md

CSV format (both files):  id,text,language,expect,allergens,kind
    expect     trigger  the message must go to the allergy handler
               pref     an ordinary gluten-free preference: NOT the handler (menu answer + cross-contact note)
               none     must be left alone
    allergens  pipe-separated canonical keys the detector must find (tree_nuts|peanuts|dairy|gluten|fish|shellfish|egg|soy|sesame|mustard);
               blank = not checked

The development set was written together with the detector and may be used to tune it. The holdout must NOT be used to
tune anything: run it once, report it, and if it exposes a miss, record the miss and add NEW dev examples instead.

With --baseline the old intent classifier's route for every `trigger` row is shown too (the "before" picture).
"""

import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import allergy  # noqa: E402

DEV = ROOT / "data" / "allergy_dev.csv"


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{**r, "allergens": [a for a in r["allergens"].split("|") if a]} for r in csv.DictReader(f)]


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n (honest at small n and at 0% / 100%)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def run(rows, matrix=None):
    out = []
    for r in rows:
        d = allergy.detect_allergy(r["text"])
        found = set(d.allergens)
        out.append({
            **r, "detection": d,
            "ok": (d.triggered if r["expect"] == "trigger" else (d.gluten_preference and not d.triggered) if r["expect"] == "pref"
                   else not d.triggered and not d.gluten_preference),
            "allergens_ok": set(r["allergens"]) <= found,
        })
    return out


def reply_checks(results, matrix=None):
    """Every triggered message must get an acceptable reply that names only dishes the matrix (or the guest) mentions."""
    matrix = matrix or allergy.default_matrix()
    bad = []
    for r in results:
        d = r["detection"]
        if not d.triggered:
            continue
        for booking_open in (False, True):
            reply = allergy.build_reply(d, matrix, booking_open)
            allowed = set(d.dishes)
            for a in d.allergens:
                for names in matrix.dishes_with(a).values():
                    allowed |= set(names)
            named = {dish for dish in allergy.dish_names() if dish.lower() in reply.lower()}
            if not allergy.reply_is_acceptable(reply) or not named <= allowed:
                bad.append((r["id"], r["text"], sorted(named - allowed)))
    return bad


def baseline_routes(results):
    """The route the OLD system (intent classifier alone) chose for the messages that must now be handled as allergy."""
    from intent_classifier import IntentClassifier
    from routing import decide_route

    clf = IntentClassifier.load(ROOT / "models" / "intent_clf.joblib")
    return Counter(decide_route(clf.predict(r["text"]), None, None).route for r in results if r["expect"] == "trigger")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions(dataset_path):
    """SHA-256 of everything that determines the result, so a report says exactly which detector it evaluated."""
    files = {"allergy.py (detector and reply templates)": ROOT / "allergy.py", "data set evaluated": Path(dataset_path),
             "data/allergy_dev.csv (development set)": DEV, "data/allergen_matrix.csv": allergy.MATRIX_PATH}
    return {name: sha256(path) for name, path in files.items()}


def report(title, results, baseline=None, version_hashes=None):
    trig = [r for r in results if r["expect"] == "trigger"]
    pref = [r for r in results if r["expect"] == "pref"]
    none = [r for r in results if r["expect"] == "none"]
    hit = sum(r["ok"] for r in trig)
    fp = sum(not r["ok"] for r in none)
    lo, hi = wilson(hit, len(trig))
    flo, fhi = wilson(fp, len(none))
    checked = [r for r in trig if r["allergens"]]
    al_ok = sum(r["allergens_ok"] for r in checked)
    lines = [f"# {title}", ""]
    if version_hashes:
        lines += ["Versions evaluated (SHA-256):", "", "| file | sha256 |", "|---|---|",
                  *[f"| {name} | `{digest}` |" for name, digest in version_hashes.items()], ""]
    lines += [f"{len(results)} messages: {len(trig)} must trigger, {len(pref)} gluten preferences, {len(none)} must be left alone.", "",
             "| measure | result |", "|---|---|",
             f"| recall on messages that must trigger | **{hit}/{len(trig)}** = {hit / max(1, len(trig)):.1%} (95% CI {lo:.1%} to {hi:.1%}) |",
             f"| allergen identified correctly (where an expected allergen is given) | {al_ok}/{len(checked)} |",
             f"| gluten preference handled as a preference | {sum(r['ok'] for r in pref)}/{len(pref)} |",
             f"| false positives on messages that must be left alone | **{fp}/{len(none)}** = {fp / max(1, len(none)):.1%} (95% CI {flo:.1%} to {fhi:.1%}) |", ""]
    bad = reply_checks(results)
    lines += [f"Replies checked: every triggered message, with and without an open booking. **Failing the reply safety check: {len(bad)}.**", ""]
    lines += ["## By group", "", "| language | must trigger: caught | left alone: correct |", "|---|---|---|"]
    by = defaultdict(lambda: [0, 0, 0, 0])
    for r in results:
        a = by[r["language"]]
        if r["expect"] == "trigger":
            a[1] += 1
            a[0] += r["ok"]
        elif r["expect"] == "none":
            a[3] += 1
            a[2] += r["ok"]
    for lang, (h, n, k, m) in sorted(by.items()):
        lines.append(f"| {lang} | {h}/{n} | {k}/{m} |")
    lines += ["", "| kind of trigger | caught |", "|---|---|"]
    kinds = defaultdict(lambda: [0, 0])
    for r in trig:
        kinds[r["kind"]][1] += 1
        kinds[r["kind"]][0] += r["ok"]
    lines += [f"| {k} | {h}/{n} |" for k, (h, n) in sorted(kinds.items())]
    misses = [r for r in results if not r["ok"] or (r["expect"] == "trigger" and r["allergens"] and not r["allergens_ok"])]
    lines += ["", "## Misses and false positives", ""]
    if misses:
        lines += ["| id | expected | message | found |", "|---|---|---|---|"]
        for r in misses:
            d = r["detection"]
            lines.append(f"| {r['id']} | {r['expect']} {'|'.join(r['allergens'])} | {r['text']} | triggered={d.triggered} {d.reason} {','.join(d.allergens)} pref={d.gluten_preference} |")
    else:
        lines.append("None.")
    if baseline is not None:
        lines += ["", "## Before: where the OLD system (intent classifier alone) sent the messages that must trigger", "",
                  "| route | messages |", "|---|---|", *[f"| {k} | {v} |" for k, v in baseline.most_common()],
                  "", "None of these reached an allergen-aware handler (there was none)."]
    return "\n".join(lines) + "\n", {"hit": hit, "n_trig": len(trig), "fp": fp, "n_none": len(none), "bad_replies": len(bad)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    holdout = argv[argv.index("--holdout") + 1] if "--holdout" in argv else None
    path = Path(holdout) if holdout else DEV
    results = run(load(path))
    title = "Allergy detector: fresh holdout" if holdout else "Allergy detector: development set"
    text, summary = report(title, results, baseline_routes(results) if "--baseline" in argv or not holdout else None, versions(path))
    out = ROOT / "reports" / ("allergy_holdout.md" if holdout else "allergy_dev.md")
    out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if summary["hit"] == summary["n_trig"] and summary["fp"] == 0 and summary["bad_replies"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
