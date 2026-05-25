"""Emergency-protection subpackage.

Exports the public surface — :class:`EmergencyProtection` is the only
class that other services should construct directly.
"""

from .protection import EmergencyProtection
from .triggers import EmergencyTriggers, TriggerEvaluation

__all__ = ["EmergencyProtection", "EmergencyTriggers", "TriggerEvaluation"]
