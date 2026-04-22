"""
Сохранение и сравнение словаря предсказаний user_id -> [item_id, ...].

Формат файла: JSON с ключами-пользователями в виде строк (так принято в JSON).

1) Сохранить предикты (ячейка в ноутбуке, из корня Week 9 на PYTHONPATH или так):
    from predictions_io import save_predictions_file
    max_k = 300
    uids = sorted(int(u) for u in test_data.ground_truth.keys())
    sasrec.eval()
    preds = sasrec.predict(uids, topk=max_k)
    save_predictions_file(preds, "ckpts/preds_mps.json", meta={"max_k": max_k})

2) Сравнить два файла:
    python predictions_io.py ckpts/preds_mps.json ckpts/preds_cuda.json
    python predictions_io.py ckpts/a.json ckpts/b.json -k 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

def predictions_to_jsonable(predictions: Dict[int, List[int]]) -> Dict[str, List[int]]:
    return {str(uid): [int(i) for i in items] for uid, items in predictions.items()}


def predictions_from_jsonable(raw: Dict[str, Any]) -> Dict[int, List[int]]:
    return {int(uid): [int(i) for i in items] for uid, items in raw.items()}


def save_predictions_file(
    predictions: Dict[int, List[int]],
    filepath: str | Path,
    *,
    meta: Dict[str, Any] | None = None,
) -> None:
    """
    Пишет JSON: {"meta": {...}, "predictions": {"0": [..], "1": [..], ...}}.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "meta": dict(meta) if meta else {},
        "predictions": predictions_to_jsonable(predictions),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=0), encoding="utf-8")


def load_predictions_file(filepath: str | Path) -> Tuple[Dict[int, List[int]], Dict[str, Any]]:
    path = Path(filepath)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "predictions" in data:
        preds = predictions_from_jsonable(data["predictions"])
        meta = data.get("meta", {})
    else:
        # совместимость: весь файл — один словарь str -> list
        preds = predictions_from_jsonable(data)
        meta = {}
    return preds, meta


def _first_diff_index(a: List[int], b: List[int]) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def compare_prediction_dicts(
    left: Dict[int, List[int]],
    right: Dict[int, List[int]],
    *,
    k: int | None = None,
) -> Dict[str, Any]:
    users_l, users_r = set(left), set(right)
    only_l = sorted(users_l - users_r)
    only_r = sorted(users_r - users_l)
    common = sorted(users_l & users_r)

    mismatch_users: List[int] = []
    for uid in common:
        pl, pr = left[uid], right[uid]
        if k is not None:
            pl, pr = pl[:k], pr[:k]
        if pl != pr:
            mismatch_users.append(uid)

    first_diffs: List[Tuple[int, int, int | None, int | None, int]] = []
    for uid in mismatch_users[:20]:
        pl, pr = left[uid], right[uid]
        if k is not None:
            pl, pr = pl[:k], pr[:k]
        j = _first_diff_index(pl, pr)
        if j is None:
            continue
        av = pl[j] if j < len(pl) else None
        bv = pr[j] if j < len(pr) else None
        first_diffs.append((uid, j, av, bv, len(pl)))

    return {
        "n_left": len(left),
        "n_right": len(right),
        "n_common": len(common),
        "only_in_left": only_l,
        "only_in_right": only_r,
        "n_mismatch": len(mismatch_users),
        "mismatch_user_ids": mismatch_users,
        "sample_first_diffs": first_diffs,
    }


def format_compare_report(r: Dict[str, Any], path_left: str, path_right: str) -> str:
    lines = [
        f"Compare: {path_left!r} vs {path_right!r}",
        f"  users: left={r['n_left']}, right={r['n_right']}, common={r['n_common']}",
    ]
    if r["only_in_left"] or r["only_in_right"]:
        lines.append(f"  only in left: {len(r['only_in_left'])} (show up to 5): {r['only_in_left'][:5]}")
        lines.append(f"  only in right: {len(r['only_in_right'])} (show up to 5): {r['only_in_right'][:5]}")
    lines.append(
        f"  lists differ for {r['n_mismatch']} / {r['n_common']} common users"
        f"  ({(1 - r['n_mismatch'] / r['n_common']) * 100:.4f}% identical lists)"
        if r["n_common"]
        else "  (no common users)"
    )
    if r["sample_first_diffs"]:
        lines.append("  first position diffs (up to 20 users: uid, index, value_left, value_right, len_left):")
        for row in r["sample_first_diffs"]:
            lines.append(f"    {row}")
    return "\n".join(lines)


def compare_prediction_files(
    path_left: str | Path,
    path_right: str | Path,
    *,
    k: int | None = None,
) -> Dict[str, Any]:
    pl, _ = load_predictions_file(path_left)
    pr, _ = load_predictions_file(path_right)
    r = compare_prediction_dicts(pl, pr, k=k)
    print(format_compare_report(r, str(path_left), str(path_right)))
    return r


def main() -> None:
    p = argparse.ArgumentParser(description="Сравнить два JSON-файла с предсказаниями")
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument(
        "-k",
        type=int,
        default=None,
        help="сравнивать только префиксы длины k (как @K); по умолчанию — весь список",
    )
    args = p.parse_args()
    compare_prediction_files(args.left, args.right, k=args.k)


if __name__ == "__main__":
    main()
