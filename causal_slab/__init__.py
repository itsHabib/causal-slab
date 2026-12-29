"""Local ECS operations and the guarded slabd client."""

from ecs import *
from ecs import __all__ as _local_api, __version__
from .client import (Behind, Client, Info, NotPrimary, Observation, Receipt,
                     RPCError, StaleObservation, UnknownOutcome)

__all__ = [*_local_api, "Behind", "Client", "Info", "NotPrimary", "Observation",
           "Receipt", "RPCError", "StaleObservation", "UnknownOutcome"]
