"""Public entry points for dataset loading and single-example preparation.

Module responsibilities:
    load: Read raw rows from a mapping, JSONL path, or existing iterable.
    prompt: Render text, token IDs, and chat messages into text and tokens.
    prepare: Validate prompt, SFT, and preference rows and derive labels/masks.
    examples: Define the returned data structures, rather than another stage.

``prepare_rows`` loads a source and collects all prepared examples in memory.
Trainers can also call ``prepare_*`` on individual rows after batching them.
Batch scheduling and PyTRIO Datum materialization belong to the runtime layer.
The same preparation functions and example types are also exported by
``triotune.api``, together with the shared Datum and scoring helpers.
"""

from .examples import (
    IGNORE_INDEX,
    ImagePreferenceExample,
    ImagePromptExample,
    ImageSupervisedExample,
    PreferenceExample,
    PromptExample,
    SupervisedExample,
    get_prepared_input,
)
from .images import (
    ImageLimits,
    ResolvedImage,
    normalize_content,
    normalize_openai_chat_content,
    normalize_openai_responses_content,
    resolve_image,
    resolve_image_async,
    resolve_image_paths,
)
from .model_input import PreparedInput
from .processor_resolver import (
    PROCESSOR_ADAPTERS,
    ProcessorAdapterMapping,
    ProcessorAdapterRegistry,
    ProcessorIdentity,
    ProcessorResolutionError,
    ProcessorResolver,
    register_processor_mapping,
)
from .vision import MediaContext
from .load import load_rows
from .prepare import prepare_preference, prepare_prompt, prepare_rows, prepare_sft
from .prompt import RenderedPrompt, render_prompt
from .registry import (
    DatasetRegistration,
    DatasetRegistry,
    load_dataset_registry,
    register_dataset_info,
)
from .sources import (
    DatasetBundle,
    DatasetCollection,
    DatasetProvenance,
    LoadedDataset,
    dataset_provenance_metadata,
    load_dataset_bundle,
    load_dataset_source,
    load_registered_dataset,
    register_dataset_converter,
)
from .syntax import DatasetReference, parse_dataset_reference

__all__ = [
    "IGNORE_INDEX",
    "PreparedInput",
    "ProcessorAdapterMapping",
    "ProcessorAdapterRegistry",
    "ProcessorIdentity",
    "ProcessorResolutionError",
    "ProcessorResolver",
    "PROCESSOR_ADAPTERS",
    "MediaContext",
    "ImagePromptExample",
    "ImageSupervisedExample",
    "ImagePreferenceExample",
    "get_prepared_input",
    "ImageLimits",
    "ResolvedImage",
    "normalize_content",
    "normalize_openai_chat_content",
    "normalize_openai_responses_content",
    "resolve_image",
    "resolve_image_async",
    "resolve_image_paths",
    "DatasetBundle",
    "DatasetCollection",
    "DatasetProvenance",
    "DatasetReference",
    "DatasetRegistration",
    "DatasetRegistry",
    "LoadedDataset",
    "PreferenceExample",
    "PromptExample",
    "RenderedPrompt",
    "SupervisedExample",
    "dataset_provenance_metadata",
    "load_dataset_bundle",
    "load_dataset_registry",
    "load_dataset_source",
    "load_registered_dataset",
    "load_rows",
    "parse_dataset_reference",
    "prepare_preference",
    "prepare_prompt",
    "prepare_rows",
    "prepare_sft",
    "register_dataset_converter",
    "register_dataset_info",
    "register_processor_mapping",
    "render_prompt",
]
