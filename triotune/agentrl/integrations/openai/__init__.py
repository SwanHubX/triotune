"""OpenAI-compatible tools, sessions, transports, and sampling backends.

This namespace groups the layers of the integration without hiding their
ownership boundaries: ``function_tool`` describes local callable schemas,
``Agent`` runs the tool loop, ``OpenAISession`` records identity and delayed
rewards, ``OpenAIClient`` selects a request backend, and ``OpenAIProxyServer``
offers optional local HTTP forwarding.  ``PyTRIOBackend`` is the training-only
backend that binds a fixed ``SamplingSnapshot``; ordinary provider responses
remain diagnostic API traces rather than PPO trajectories.
"""

from .agent import Agent, AgentRunResult
from .backend import ExternalOpenAIBackend, OpenAIBackend, PyTRIOBackend
from .client import OpenAIClient
from .function_tool import function_tool
from .native import (
    ModelOutput,
    ModelOutputParser,
    OpenAIChatObservationFormatter,
    OpenAINativeActionParser,
    OpenAIResponsesObservationFormatter,
    Qwen35ToolParser,
    Qwen4ToolParser,
)
from .proxy_server import OpenAIProxyServer
from .session import OpenAIInteraction, OpenAISession, OpenAITrajectoryExport, OpenAITraceBranch
from .workflow import OpenAIWorkflow, SDKRunResult
from .episode import OpenAIEpisodeExecutor
from .tool_formats import NativeToolFormat, RenderedToolProbe, register_tool_format

__all__ = [
    "NativeToolFormat",
    "RenderedToolProbe",
    "register_tool_format",
    "Agent",
    "AgentRunResult",
    "ExternalOpenAIBackend",
    "ModelOutput",
    "ModelOutputParser",
    "OpenAIBackend",
    "OpenAIChatObservationFormatter",
    "OpenAIClient",
    "OpenAIEpisodeExecutor",
    "OpenAIInteraction",
    "OpenAINativeActionParser",
    "OpenAIProxyServer",
    "OpenAIResponsesObservationFormatter",
    "OpenAISession",
    "OpenAITrajectoryExport",
    "OpenAITraceBranch",
    "OpenAIWorkflow",
    "PyTRIOBackend",
    "Qwen35ToolParser",
    "Qwen4ToolParser",
    "SDKRunResult",
    "function_tool",
]
