"""Tool registry: one place that knows every available tool.

Tools register themselves with a decorator:

    @register_tool
    class DropDuplicatesTool(BaseDataTool): ...

At startup, `tool_registry.discover()` imports every module under
`app/tools`, which runs those decorators. So:
    - add a file    -> the tool is available
    - delete a file -> the tool is gone
No list to keep in sync anywhere.
"""

import importlib
import pkgutil
from typing import Any

from app.core.exceptions import ToolError
from app.core.logger import get_logger
from app.tools.base import BaseDataTool, ToolCategory

logger = get_logger(__name__)


class ToolRegistry:
    """Holds one instance of every registered tool, keyed by name."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseDataTool] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, tool_cls: type[BaseDataTool]) -> type[BaseDataTool]:
        """Add a tool class (an instance is created once). Returns the class,
        so this can be used as a decorator."""
        name = tool_cls.name
        if name in self._tools:
            raise ToolError(f"A tool named '{name}' is already registered")
        self._tools[name] = tool_cls()
        logger.debug("Registered tool '%s' (%s)", name, tool_cls.category)
        return tool_cls

    def discover(self, package: str = "app.tools") -> int:
        """Import every module under `package` so their @register_tool runs.

        Returns:
            Number of tools registered after discovery.
        """
        root = importlib.import_module(package)
        for module in pkgutil.walk_packages(root.__path__, prefix=f"{package}."):
            importlib.import_module(module.name)
        logger.info("Tool discovery done: %d tool(s)", len(self._tools))
        return len(self._tools)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------
    def get(self, name: str) -> BaseDataTool:
        """Return a tool by name, or raise a ToolError listing the valid names."""
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"Unknown tool '{name}'", details={"available": self.names()}) from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self, category: ToolCategory | None = None) -> list[BaseDataTool]:
        """All tools, optionally only one category."""
        return [t for t in self._tools.values() if category is None or t.category == category]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def llm_schemas(self, category: ToolCategory | None = None) -> list[dict[str, Any]]:
        """Schemas for `llm.bind_tools(...)`."""
        return [t.to_llm_schema() for t in self.list_tools(category)]

    def __len__(self) -> int:
        return len(self._tools)


# The shared registry used by the whole app.
tool_registry = ToolRegistry()


def register_tool(tool_cls: type[BaseDataTool]) -> type[BaseDataTool]:
    """Class decorator: register a tool in the shared registry."""
    return tool_registry.register(tool_cls)


# ----------------------------------------------------------------------
# Manual check:  python app/tools/registry.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # When this file is run directly it is `__main__`, a separate copy of
    # the module. Import the real shared registry, the one tools register into.
    from app.tools.registry import tool_registry as registry

    count = registry.discover()
    print(f"Discovered {count} tool(s):")
    for tool in registry.list_tools():
        print(f"  [{tool.category}] {tool.name:<16} - {tool.description}")

    print("\nCleaning tools:", [t.name for t in registry.list_tools(ToolCategory.CLEANING)])

    try:
        registry.get("does_not_exist")
    except ToolError as err:
        print("Unknown tool check:", err, err.details)
