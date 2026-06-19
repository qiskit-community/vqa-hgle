"""Strategy handler registry for auto-discovery.

This module provides the registry pattern that maps config types to
handler classes, enabling automatic handler instantiation based on
which config fields are set in HGLEConfig.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from ._base_handler import StrategyHandler

# Global registry mapping config types to handler classes
_HANDLER_REGISTRY: dict[type, type[StrategyHandler]] = {}


def register_handler(config_type: type) -> Callable[[type], type]:
    """Decorator to register a handler class for a config type.

    Use this decorator on handler classes to automatically register them
    in the global registry. The pipeline will then auto-instantiate the
    handler when the corresponding config is provided.

    Example:
        @register_handler(WarmstartConfig)
        class _WarmstartHandler(StrategyHandler[WarmstartConfig]):
            ...

    Args:
        config_type: The configuration dataclass type this handler handles.

    Returns:
        Decorator function that registers the handler class.
    """

    def decorator(handler_class: type) -> type:
        _HANDLER_REGISTRY[config_type] = handler_class
        return handler_class

    return decorator


def get_handler_for_config(config: object) -> StrategyHandler | None:
    """Get a handler instance for a given config object.

    Looks up the config's type in the registry and instantiates the
    corresponding handler if found.

    Args:
        config: A strategy configuration object.

    Returns:
        Instantiated handler, or None if no handler is registered.
    """
    config_type = type(config)
    handler_class = _HANDLER_REGISTRY.get(config_type)
    if handler_class is not None:
        return handler_class(config)
    return None


def get_registered_config_types() -> list[type]:
    """Get all registered config types.

    Returns:
        List of config types that have registered handlers.
    """
    return list(_HANDLER_REGISTRY.keys())
