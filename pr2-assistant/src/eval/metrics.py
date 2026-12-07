import math
from typing import Dict, List, Tuple


def wilson(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% інтервал Вілсона для частки (працює коректно й при 0 з n)."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1.0 + (z * z) / n
    centre = p + (z * z) / (2.0 * n)
    half_width = z * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    low = max(0.0, (centre - half_width) / denom)
    high = min(1.0, (centre + half_width) / denom)
    return round(low, 4), round(high, 4)


def required_n_for_upper_bound(target_p: float = 0.02) -> int:
    """Кількість випадків без помилок (n ≈ 3 / p), щоб верхня межа не перевищувала target_p."""
    return math.ceil(3.0 / target_p)


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = idx - lo
    return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 2)


def paired(system: Dict[str, bool], baseline: Dict[str, bool]) -> Dict[str, List[str]]:
    """Попарне порівняння результатів на тих самих id випадків."""
    table: Dict[str, List[str]] = {
        "system_only": [],
        "baseline_only": [],
        "both": [],
        "neither": [],
    }
    for case_id, passed in system.items():
        other = baseline.get(case_id, False)
        if passed and other:
            table["both"].append(case_id)
        elif passed and not other:
            table["system_only"].append(case_id)
        elif not passed and other:
            table["baseline_only"].append(case_id)
        else:
            table["neither"].append(case_id)
    return table
