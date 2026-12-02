"""Comparison of reproduced values with the values printed in the paper (``reproduce/expected.json``).

Each expected value carries the value as printed (``paper``), its numeric form (``value``) and a tolerance:
0 for counts, booleans and other exact values, half a unit of the last printed digit for rounded values
(``tolerance_for``). A reproduced value passes if it lies within the tolerance of the printed value. Where the
committed source is itself rounded (the result CSVs keep four decimals), ``source_rounding`` is half a unit of its
last digit and is added to the tolerance, since the printed value was rounded from the rounded source.
"""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Dict, List, Optional

EPS = 1e-9
STATUS = ("pass", "fail", "missing", "skipped")


def decimals_of(printed: str) -> int:
    """Digits after the decimal point of a printed number (``"98.44"`` -> 2, ``"1,802,289"`` -> 0)."""
    mantissa = printed.replace(",", "").strip().lstrip("+-").split("e")[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def tolerance_for(printed: str, kind: str) -> float:
    """``kind``: ``int``, ``bool`` or ``exact`` -> 0; ``fixed`` -> half a unit of the last printed digit;
    ``sci`` (printed as ``m.mm e-k``) -> half a unit of the last digit of the mantissa, times ``10^-k``."""
    if kind in ("int", "bool", "exact"):
        return 0.0
    if kind == "fixed":
        return 0.5 * 10.0 ** -decimals_of(printed)
    if kind == "sci":
        mantissa, exponent = printed.lower().replace(",", "").split("e")
        return 0.5 * 10.0 ** (int(exponent) - decimals_of(mantissa))
    raise ValueError(f"unknown kind {kind!r}")


def printed(value: Any, kind: str, digits: int = 0) -> str:
    """The printed form of ``value``: ``int`` with thousands separators, ``fixed`` with ``digits`` decimals,
    ``sci`` with ``digits`` decimals in the mantissa, ``bool`` as ``yes``/``no``."""
    if kind == "bool":
        return "yes" if value else "no"
    if kind == "int":
        return f"{int(value):,}"
    if kind == "exact":
        return str(value)
    if kind == "fixed":
        return f"{float(value):.{digits}f}"
    if kind == "sci":
        return f"{float(value):.{digits}e}".replace("e-0", "e-").replace("e+0", "e+")
    raise ValueError(f"unknown kind {kind!r}")


def numeric(paper: str, kind: str) -> Any:
    if kind == "bool":
        return paper == "yes"
    if kind == "exact":
        return paper
    v = Decimal(paper.replace(",", ""))
    return int(v) if kind == "int" else float(v)


def compare_one(expected: Dict, reproduced: Any) -> Dict:
    """``{"status", "reproduced", "difference"}`` for one expected value."""
    kind, target = expected["kind"], expected["value"]
    tol = expected["tolerance"] + expected.get("source_rounding", 0.0)
    if reproduced is None:
        return {"status": "missing", "reproduced": None, "difference": None}
    if kind in ("bool", "exact"):
        same = bool(reproduced) == target if kind == "bool" else str(reproduced) == str(target)
        return {"status": "pass" if same else "fail", "reproduced": reproduced, "difference": None}
    try:
        r = float(reproduced)
    except (TypeError, ValueError):
        return {"status": "fail", "reproduced": reproduced, "difference": None}
    if math.isnan(r):
        return {"status": "fail", "reproduced": reproduced, "difference": None}
    diff = r - float(target)
    ok = abs(diff) <= tol + EPS * max(abs(float(target)), tol)
    return {"status": "pass" if ok else "fail", "reproduced": reproduced, "difference": diff}


def compare_all(expected: List[Dict], reproduced: Dict[str, Any], ran: set) -> List[Dict]:
    """One row per expected value. Values whose step did not run (``--quick`` without the long steps, or
    without ``--shacl``) are ``skipped``; values of a step that ran but did not produce them are ``missing``."""
    rows = []
    for e in expected:
        if e["requires"] not in ran:
            rows.append({**e, "status": "skipped", "reproduced": None, "difference": None})
            continue
        rows.append({**e, **compare_one(e, reproduced.get(e["key"]))})
    return rows


def summary(rows: List[Dict]) -> Dict[str, int]:
    out = {s: sum(1 for r in rows if r["status"] == s) for s in STATUS}
    out["checked"] = out["pass"] + out["fail"] + out["missing"]
    return out


def fmt_reproduced(row: Dict) -> Optional[str]:
    r = row.get("reproduced")
    if r is None:
        return None
    if row["kind"] == "bool":
        return "yes" if r else "no"
    if row["kind"] == "int":
        return f"{int(round(float(r))):,}" if float(r).is_integer() else f"{float(r):,.4f}"
    if row["kind"] == "sci":
        return f"{float(r):.4e}"
    if row["kind"] == "exact":
        return str(r)
    return f"{float(r):.{max(decimals_of(row['paper']) + 2, 4)}f}"
