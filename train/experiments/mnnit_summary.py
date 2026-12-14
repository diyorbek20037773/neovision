"""mnnit_eval.py natijasi (rows.json) bo'yicha video darajasidagi jadval: har qoida uchun TPR (o'g'irlik videolarida) va FPR (oddiy videolarda)."""
import json, sys
rows = [r for r in json.load(open(sys.argv[1])) if r["used"]]
S = [r for r in rows if r["cls"] == "Shoplifting"]; N = [r for r in rows if r["cls"] == "Normal"]
RULES = {
    "HAND_TO_BODY": lambda r: r["HAND_TO_BODY_AFTER_REACH"] > 0,
    "HAND_TO_BAG": lambda r: r["HAND_TO_BAG_AFTER_REACH"] > 0,
    "TANA yoki SUMKA (hozirgi pre-alert)": lambda r: r["HOT_CONCEAL_PREALERT"] > 0,
    "ITEM_CONCEALED": lambda r: r["ITEM_CONCEALED"] > 0,
    "ITEM_GONE_AFTER_CONCEAL": lambda r: r["ITEM_GONE_AFTER_CONCEAL"] > 0,
    "SUMKA va ITEM_GONE": lambda r: r["HAND_TO_BAG_AFTER_REACH"] > 0 and r["ITEM_GONE_AFTER_CONCEAL"] > 0,
    "ITEM_CONCEALED va ITEM_GONE": lambda r: r["ITEM_CONCEALED"] > 0 and r["ITEM_GONE_AFTER_CONCEAL"] > 0,
}
print(f"videolar: o'g'irlik {len(S)}, oddiy {len(N)}\n")
print(f"{'qoida':38s} {'o`g`irlikda (TPR)':>18s} {'oddiyda (FPR)':>16s}")
for k, f in RULES.items():
    tp = sum(map(f, S)); fp = sum(map(f, N))
    print(f"{k:38s} {tp:3d}/{len(S)} = {tp / max(1, len(S)):.2f}   {fp:3d}/{len(N)} = {fp / max(1, len(N)):.2f}")
