"""Select the inherited layer-zero compaction path for V3 only."""

from collections.abc import Callable

import torch


def install(model) -> Callable[[], None]:
    """Install uniform reuse for one policy in its dedicated runner process.

    The official decoder compacts the hidden and query rows at its first
    pruning point, then carries those rows into all subsequent layers. A
    single layer-zero pruning point therefore applies one mask to every layer.
    """
    from experiments.robot import openvla_utils

    decoder = model.language_model.model
    original_pruning_locations = decoder.pruning_loc
    if tuple(original_pruning_locations) != (2, 6, 9, 11) or len(decoder.layers) != 32:
        raise ValueError("Expected the frozen V2 decoder with 32 layers and pruning at 2, 6, 9 and 11")

    original_schedule = openvla_utils.get_layer_mask_schedule
    schedule = torch.ones(len(decoder.layers), dtype=torch.float32, device=next(decoder.parameters()).device)

    def full_eligible_reuse(_previous_attentions):
        # The inherited selector installs this only when eligible positions
        # exist. Previous attention still feeds the unchanged relevance filter.
        return schedule

    decoder.pruning_loc = [0]
    openvla_utils.get_layer_mask_schedule = full_eligible_reuse

    def restore() -> None:
        decoder.pruning_loc = original_pruning_locations
        openvla_utils.get_layer_mask_schedule = original_schedule

    return restore
