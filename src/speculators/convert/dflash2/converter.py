"""DFlash2 checkpoint converter.

Converts an external DFlash2 checkpoint (e.g. ``incoai/GLM-5.3-Flash-DFlash2``) to a
Speculators checkpoint that loads with ``DFlash2DraftModel.from_pretrained(path)``.

The external format is the DFlash one plus the convolution and candidate selector
settings in ``dflash_config``, so conversion reuses ``DFlashConverter`` and copies
those settings into ``DFlash2SpeculatorConfig``.
"""

from typing import Any, ClassVar

from speculators.convert.dflash.converter import DFlashConverter
from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig

__all__ = ["DFlash2Converter"]

_DFLASH2_FIELDS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)


class DFlash2Converter(DFlashConverter):
    """Convert an external DFlash2 checkpoint to speculators format."""

    algorithm: ClassVar[str] = "dflash2"
    config_class: ClassVar[type[DFlash2SpeculatorConfig]] = DFlash2SpeculatorConfig
    model_class: ClassVar[type[DFlash2DraftModel]] = DFlash2DraftModel

    def _algorithm_fields(self, dflash_config: dict) -> dict[str, Any]:
        missing = [field for field in _DFLASH2_FIELDS if field not in dflash_config]
        if missing:
            raise ValueError(
                f"Checkpoint `dflash_config` is missing DFlash2 fields: {missing}"
            )
        return {field: dflash_config[field] for field in _DFLASH2_FIELDS}
