"""Glucose unit conversion and validation helpers."""

MMOL_TO_MG_DL_FACTOR = 18.0182


def normalize_unit_name(unit: str | None) -> str:
    """Normalize common glucose unit strings to 'mg/dL' or 'mmol/L'."""
    if not unit:
        return "mg/dL"
    cleaned = unit.strip().lower().replace(" ", "")
    if cleaned in {"mmol/l", "mmoll", "mmol"}:
        return "mmol/L"
    if cleaned in {"mg/dl", "mgdl", "mg"}:
        return "mg/dL"
    raise ValueError(f"Unsupported glucose unit: {unit!r}")


def convert_to_mg_dl(value: float, unit: str | None = "mg/dL") -> float:
    """Convert glucose measurement from mg/dL or mmol/L to mg/dL."""
    normalized = normalize_unit_name(unit)
    if normalized == "mmol/L":
        return round(float(value) * MMOL_TO_MG_DL_FACTOR, 2)
    return float(value)
