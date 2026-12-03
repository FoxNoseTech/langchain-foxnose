"""LangChain integration for FoxNose — the knowledge layer for RAG and AI agents."""

from langchain_foxnose._version import __version__
from langchain_foxnose.files import FoxNoseFilesLoader
from langchain_foxnose.loaders import FoxNoseLoader
from langchain_foxnose.retrievers import FoxNoseRetriever
from langchain_foxnose.tools import create_foxnose_tool, format_document_for_agent
from langchain_foxnose.writers import FoxNoseBatchWriteError, FoxNoseWriter

__all__ = [
    "FoxNoseBatchWriteError",
    "FoxNoseFilesLoader",
    "FoxNoseLoader",
    "FoxNoseRetriever",
    "FoxNoseWriter",
    "__version__",
    "create_foxnose_tool",
    "format_document_for_agent",
]
