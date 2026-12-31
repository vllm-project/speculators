"""
Configuration classes for Speculators library.

This module contains the configuration classes for speculative decoding
implementations in the Speculators library. These includes configurations for
token proposal methods, verifier models, speculative decoding algorithms,
and speculator models.

The configurations use Pydantic for validation, serialization, and deserialization,
and extend Hugging Face's PretrainedConfig where appropriate to maintain compatibility
with the transformers ecosystem.

Classes:
    TokenProposalConfig: Base configuration for token proposal methods
    VerifierConfig: Configuration for verifier models with compatibility validation
    SpeculatorsConfig: Configuration for speculative decoding implementations
    SpeculatorModelConfig: Configuration for speculator models with transformers
        compatibility
"""

import logging
import os
from importlib.metadata import version
from typing import Any, ClassVar

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from transformers import AutoConfig, PretrainedConfig

from speculators.proposals import TokenProposalConfig
from speculators.utils import PydanticClassRegistryMixin, ReloadableBaseModel

logger = logging.getLogger("speculators")

__all__ = [
    "SpeculatorModelConfig",
    "SpeculatorsConfig",
    "VerifierConfig",
    "reload_schemas",
]


class VerifierConfig(BaseModel):
    """
    The base config for a verifier model which defines the parameters that are required
    to either load the original verifier model or validate compatibility with a new
    verifier based on the the architecture and tokenizers/processor properties.
    It provides convenience methods to extract the required parameters from a
    PretrainedConfig object.
    """

    @classmethod
    def from_config(
        cls, config: PretrainedConfig, name_or_path: str | None = "UNSET"
    ) -> "VerifierConfig":
        """
        Create a VerifierConfig from a PretrainedConfig object.
        Used to extract the required parameters from the original verifier
        config and create a VerifierConfig object.

        :param config: The PretrainedConfig object to extract the parameters from.
        :param name_or_path: The name or path for the verifier model.
            Set to None to not add a specific name_or_path.
            If not provided, the name_or_path from the config will be used.
        :return: A VerifierConfig object with the extracted parameters.
        """
        config_dict = config.to_dict()

        if name_or_path == "UNSET":
            name_or_path = (
                getattr(config, "name_or_path", None)
                or config_dict.get("_name_or_path", None)
                or config_dict.get("name_or_path", None)
            )

        return cls._from_config_dict(name_or_path, config_dict)

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs: Any) -> "VerifierConfig":
        """
        Create a VerifierConfig by reading the verifier's published config.json.

        Unlike :meth:`from_config`, which extracts fields from an already-loaded
        ``PretrainedConfig`` object (e.g. a freshly built draft decoder config that
        has no ``architectures`` set), this reads the verifier's ``config.json``
        directly so ``architectures`` reflects the real verifier (for example
        ``["Qwen3ForCausalLM"]``).

        :param name_or_path: The Hugging Face id or local path of the verifier model.
        :param kwargs: Forwarded to ``PretrainedConfig.get_config_dict`` (e.g.
            ``cache_dir``, ``revision``).
        :return: A VerifierConfig with the verifier's name_or_path and architectures.
        """
        config_dict, _ = PretrainedConfig.get_config_dict(name_or_path, **kwargs)
        return cls._from_config_dict(name_or_path, config_dict)

    @classmethod
    def _from_config_dict(
        cls, name_or_path: str | None, config: dict
    ) -> "VerifierConfig":
        # Model implementations import this config module during registration.
        from speculators.models.utils import get_verifier_properties  # noqa: PLC0415

        text = config.get("text_config")
        inner = text.get("model_type") if isinstance(text, dict) else None
        model_type = inner or config.get("model_type")
        return cls(
            name_or_path=name_or_path,
            architectures=config.get("architectures") or [],
            aux_hidden_state=get_verifier_properties(model_type).aux_hidden_state,
        )

    aux_hidden_state: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Verifier feature source used during extraction and serving.",
    )
    name_or_path: str | None = Field(
        description=(
            "The name as a Hugging Face id or path to the verifier model "
            "used for the speculator. Used to dynamically load the verifier the "
            "speculator was created for."
        ),
    )
    architectures: list[str] = Field(
        description=(
            "The architectures for the original verifier as found in its config.json. "
            "Used to validate architecture compatibility of different verifiers "
            "with the speculator, if needed."
        ),
    )


class SpeculatorsConfig(ReloadableBaseModel):
    """
    The base config for a spec decode implementation which defines the parameters
    required to implement a speculators algorithm for the parent, speculator model.
    It includes details on the algorithm, token proposals, and the verifier model.
    """

    algorithm: str = Field(
        description=(
            "The speculative decoding algorithm the speculator implements. "
            "Must be an algorithm name from the Speculators library. "
        ),
    )
    proposal_methods: list[TokenProposalConfig] = Field(
        description=(
            "The token proposal methods supported by the speculator. "
            "Must be a list of supported proposal configs from the Speculators repo."
        ),
    )
    default_proposal_method: str = Field(
        description=(
            "The default token proposal method to use when no method is specified. "
            "Must be the proposal_type for one of items in the proposal_methods list."
        ),
    )
    verifier: VerifierConfig = Field(
        description=(
            "The config for the verifier the speculator was created for. "
            "Used to auto load the verifier when the speculator is loaded, if needed. "
            "Also used to validate the verifier architecture and tokenizer "
            "compatibility for a new verifier, if needed."
        ),
    )
    languages: list[str] | None = Field(
        default=None,
        description=(
            "BCP 47 tags (e.g. 'en', 'zh-Hans') of the languages the training data "
            "and draft vocabulary were built for. Set only when the trainer declares "
            "them; unset means unknown. Not written to the config when unset."
        ),
    )

    @field_validator("languages", mode="before")
    @classmethod
    def _normalize_languages(cls, value: Any) -> list[str] | None:
        # Strip tags. Treat malformed values as unset, as vLLM does: metadata must
        # never block loading a checkpoint, and unset is not written back.
        if value is None:
            return None
        if isinstance(value, list) and all(isinstance(tag, str) for tag in value):
            tags = [tag.strip() for tag in value]
            if tags and all(tags):
                return tags
        logger.warning(
            "Ignoring speculators_config.languages=%r: expected a non-empty list of "
            "BCP 47 tags such as ['en', 'zh-Hans'].",
            value,
        )
        return None

    @model_serializer(mode="wrap")
    def _omit_unset_languages(self, handler) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("languages") is None:
            data.pop("languages", None)
        return data

    @model_validator(mode="after")
    def check_default_proposal_method(self) -> "SpeculatorsConfig":
        """Validate default_proposal_method is one of the proposal_methods."""
        available = [method.proposal_type for method in self.proposal_methods]
        if self.default_proposal_method not in available:
            raise ValueError(
                "default_proposal_method "
                f"'{self.default_proposal_method}' must match the proposal_type of "
                f"one of the configured proposal_methods. Available proposal types: "
                f"{available}."
            )
        return self


class SpeculatorModelConfig(PydanticClassRegistryMixin, PretrainedConfig):
    """
    The base config for a speculator model and implementation which defines the
    hyperparameters and settings required to implement a speculator model.
    It includes details on the speculator model architecture along with the
    speculators config describing the algorithm, token proposals, and verifier model.

    It inherits from the Transformers PretrainedConfig class to ensure full
    compatibility with standard Transformers model pathways while building on
    the standard methods for PretrainedConfigs to load, save, and push to the HF hub.

    This is the main config which maps to the config.json file for saved speculators.
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        **kwargs,
    ) -> "SpeculatorModelConfig":
        """
        Load a SpeculatorModelConfig from the name/id of a model on the Hugging Face Hub
        or from a local directory. Will automatically instantiate the correct config
        from speculators.models package.

        :param pretrained_model_name_or_path: The name or path to the pretrained model.
        :param cache_dir: The directory to cache the config in.
        :param force_download: Whether to force download the config from the Hub.
        :param local_files_only: Whether to use local files, not download from the Hub.
        :param token: The token to use for authentication with the Hub.
        :param revision: The revision of the config to load from the Hub.
        :param kwargs: Additional keyword arguments to pass to the config.
        :return: A SpeculatorModelConfig object with the loaded parameters.
        """
        # Transformers config loading
        config_dict, kwargs = cls.get_config_dict(
            pretrained_model_name_or_path,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            **kwargs,
        )

        if "speculators_model_type" not in config_dict:
            # Conversion pathway
            raise NotImplementedError(
                "Loading a non-speculator model config is not supported yet."
            )

        return cls.from_dict(config_dict, **kwargs)

    @classmethod
    def from_dict(
        cls, config_dict: dict[str, Any], **kwargs
    ) -> "SpeculatorModelConfig":
        """
        Create a SpeculatorModelConfig from a dictionary, automatically instantiating
        the correct subclass based on the speculators_model_type field.

        :param config_dict: Dictionary containing the configuration
        :param kwargs: Additional keyword arguments that override config values
        :return: A SpeculatorModelConfig instance of the appropriate subclass
        """
        dict_obj = {**config_dict, **kwargs}

        if "speculators_model_type" not in dict_obj:
            raise ValueError(
                "The config dictionary must contain the 'speculators_model_type' field "
                "for loading a SpeculatorModelConfig in the Speculators library."
            )

        return cls.model_validate(dict_obj)

    @classmethod
    def __pydantic_schema_base_type__(cls) -> type["SpeculatorModelConfig"]:
        if cls.__name__ == "SpeculatorModelConfig":
            return cls

        return SpeculatorModelConfig

    # Pydantic configuration
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # Registry configuration
    auto_package: ClassVar[str] = "speculators.models"
    registry_auto_discovery: ClassVar[bool] = True
    schema_discriminator: ClassVar[str] = "speculators_model_type"

    # PretrainedConfig class attributes
    model_type: ClassVar[str] = "speculator_model"  # type: ignore[misc]
    base_config_key: ClassVar[str] = ""  # type: ignore[misc]
    sub_configs: ClassVar[dict[str, type[PretrainedConfig]]] = {}  # type: ignore[misc,assignment]
    is_composition: ClassVar[bool] = False  # type: ignore[misc]
    attribute_map: ClassVar[dict[str, str]] = {}  # type: ignore[misc]
    base_model_tp_plan: ClassVar[dict[str, Any] | None] = None  # type: ignore[misc]
    base_model_pp_plan: ClassVar[dict[str, Any] | None] = None  # type: ignore[misc]
    base_model_ep_plan: ClassVar[dict[str, Any] | None] = None  # type: ignore[misc]
    has_no_defaults_at_init: ClassVar[bool] = False  # type: ignore[misc]
    keys_to_ignore_at_inference: ClassVar[list[str]] = []  # type: ignore[misc]
    _auto_class: ClassVar[str | None] = ""  # type: ignore[misc]

    # Speculator model instance attributes
    speculators_model_type: str = Field(
        default="",
        description="The type of model from the Speculators repo this config is for.",
    )
    speculators_version: str = Field(
        default=version("speculators"),
        description="Version of the speculators library",
    )
    speculators_config: SpeculatorsConfig = Field(  # type: ignore[assignment]
        default=None,
        description=(
            "The speculators config describing what the model implements and creation. "
            "Contains information about the algorithm, proposal methods, and verifier."
        ),
    )

    def __init__(self, **kwargs):
        # initialize the Pydantic arguments first to set all valid fields
        PydanticClassRegistryMixin.__init__(self, **kwargs)

        # reset kwargs handled by Pydantic so PretrainedConfig doesn't override
        for field in self.__class__.model_fields:
            kwargs[field] = getattr(self, field)

        # strip ClassVars so PretrainedConfig.__post_init__ doesn't try to
        # setattr them (pydantic blocks setattr on ClassVar names)
        class_vars = self.__class__.__class_vars__
        for cv in class_vars:
            kwargs.pop(cv, None)

        # initialize the Hugging Face PretrainedConfig arguments for the model
        PretrainedConfig.__init__(self, **kwargs)

        # ensure we always update the transformers version
        self.transformers_version = version("transformers")

    @field_serializer("transformer_layer_config", check_fields=False)
    def serialize_transformer_config(self, value: PretrainedConfig) -> dict[str, Any]:
        """Serialize a decoder config using the Transformers diff format."""
        decoder = value.to_diff_dict()
        # vLLM reads the draft HF config from transformer_layer_config.
        spec = self.speculators_config
        if spec and spec.verifier.aux_hidden_state:
            decoder["aux_hidden_state"] = spec.verifier.aux_hidden_state
        return decoder

    @field_validator("transformer_layer_config", mode="before", check_fields=False)
    @classmethod
    def validate_transformer_config(cls, value: Any) -> PretrainedConfig:
        """Resolve decoder dictionaries, retaining each subclass's default type."""
        if not isinstance(value, dict):
            return value

        if "model_type" in value:
            config_class = AutoConfig.for_model(value["model_type"]).__class__
        else:
            field = cls.model_fields["transformer_layer_config"]
            config_class = type(field.get_default(call_default_factory=True))
        return config_class(**value)

    def to_dict(self) -> dict[str, Any]:
        """
        :return: A dictionary representation of the full config, including the
            PretrainedConfig variables and Pydantic model fields.
        """
        pretrained_dict = super().to_dict()
        model_dict = self.model_dump()
        config_dict = {**pretrained_dict, **model_dict}

        # strip all class variables and metadata that are not needed in the output
        for key in (
            "model_config",
            "auto_package",
            "registry_auto_discovery",
            "schema_discriminator",
            "model_type",
            "base_config_key",
            "sub_configs",
            "is_composition",
            "attribute_map",
            "base_model_tp_plan",
            "base_model_pp_plan",
            "base_model_ep_plan",
            "has_no_defaults_at_init",
            "keys_to_ignore_at_inference",
            "_auto_class",
        ):
            config_dict.pop(key, None)

        return config_dict

    def to_diff_dict(self) -> dict[str, Any]:
        """
        :return: A dictionary representation of a simplified config,
            including only the PretrainedConfig fields that have been modified
            or set, along with all Pydantic fields.
        """
        return super().to_diff_dict()

    @classmethod
    def __init_subclass__(cls, **kwargs):
        # transformers >= 5.x injects its own __init__ on subclasses; call super
        # first then restore ours if it was replaced.
        super().__init_subclass__(**kwargs)
        injected = cls.__dict__.get("__init__")
        if injected is not None and injected is not SpeculatorModelConfig.__init__:
            cls.__init__ = SpeculatorModelConfig.__init__  # type: ignore[method-assign]

    @classmethod
    def reload_schema(cls):
        # Rebuild registered subclasses too — each inherits from PretrainedConfig
        # and hits the same torch annotation issue. See pydantic_utils.py for why
        # _types_namespace is needed and is backwards compatible.
        cls.model_rebuild(force=True, _types_namespace={"torch": torch})
        for subcls in (cls.registry or {}).values():
            subcls.model_rebuild(force=True, _types_namespace={"torch": torch})

    def __iter__(self):
        # Pydantic's __iter__ yields (key, value) tuples, but transformers
        # expects string keys. Delegate to PretrainedConfig's __iter__.
        return PretrainedConfig.__iter__(self)

    # transformers >= 5.x adds validate() which conflicts with Pydantic v2's
    # validate() classmethod. Guard so we don't stub it on older transformers.
    if "validate" in vars(PretrainedConfig):

        def validate(self) -> None:  # type: ignore[override]
            pass


def reload_schemas():
    """
    Rebuild config schemas after importing and registering implementations.

    Registration does not rebuild Pydantic's tagged unions. Rebuild proposals
    before their containing config, then rebuild model configs.
    """
    TokenProposalConfig.reload_schema()
    SpeculatorsConfig.reload_schema()
    SpeculatorModelConfig.reload_schema()
