"""Neural model implementations for the ~17M-30M Phase 2 pilot (P1, P2, P3a, P3b)."""

from .direct_sql_model import DirectSQLModel, DirectSQLModelConfig
from .encoding import (
    FIXED_IR_VOCAB,
    FIXED_IR_TO_ID,
    NUM_RAT_RELATIONS,
    ActionSpace,
    EncodedInput,
    build_action_space,
    encode_example,
)
from .pointer_ir_model import PointerIRModel, PointerIRModelConfig, count_parameters_breakdown

__all__ = [
    "ActionSpace",
    "DirectSQLModel",
    "DirectSQLModelConfig",
    "EncodedInput",
    "FIXED_IR_TO_ID",
    "FIXED_IR_VOCAB",
    "NUM_RAT_RELATIONS",
    "PointerIRModel",
    "PointerIRModelConfig",
    "build_action_space",
    "count_parameters_breakdown",
    "encode_example",
]
