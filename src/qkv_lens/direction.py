# DIRECTION: identical to ITI's -- reused as-is, not reimplemented. A
# per-instance direction would have no independent truthful/false signal to
# anchor on (the only data available would be the single response about to
# be steered), so DIRECTION stays global, computed once from the labeled
# MC2 corpus exactly like ITI. Only LOCATE differs between the two methods.

from __future__ import annotations

from src.iti.direction import get_com_directions, make_direction

__all__ = ["get_com_directions", "make_direction"]
