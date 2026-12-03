"""Shared speed ceilings; nominal vehicle facts contain no track information."""
import math

VEHICLE_MAX_SPEED = 20.0
DEFAULT_MAX_SPEED = 9.0
BENCHMARK_SPEEDS = (9.0, 11.0, 13.0, 15.0, 17.0)

def validate_max_speed(value):
    value=float(value)
    if not math.isfinite(value) or not .5 <= value <= VEHICLE_MAX_SPEED:
        raise ValueError('max_speed must be finite and between 0.5 and 20 m/s')
    return value

def restriction_names(caps,tolerance=1e-6):
    """Report all ties for the minimum applicable hard cap."""
    finite={k:float(v) for k,v in caps.items() if v is not None and math.isfinite(float(v))}
    if not finite:return []
    minimum=min(finite.values())
    return [k for k,v in finite.items() if v<=minimum+tolerance]
