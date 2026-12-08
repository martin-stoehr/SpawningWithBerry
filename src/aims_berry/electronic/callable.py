"""Adapter for small, home-built electronic calculators."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import (
    BaseProvider,
    ElectronicStructureRequest,
    ElectronicStructureResult,
    ProviderCapabilities,
)


class CallableProvider(BaseProvider):
    def __init__(
        self,
        function: Callable[
            [ElectronicStructureRequest], ElectronicStructureResult | dict[str, Any]
        ],
        *,
        capabilities: ProviderCapabilities | None = None,
        tensors: bool = False,
    ) -> None:
        """Wrap ``function(request)``.

        By default the calculator receives a request whose ``geometry`` and
        ``atomic_numbers`` are host NumPy arrays; pass ``tensors=True`` to receive
        the native torch tensors on the simulation device instead.  Returned arrays
        may be NumPy or torch either way.
        """
        self.function = function
        self.tensors = bool(tensors)
        self.capabilities = capabilities or ProviderCapabilities(nacs=True, complex_values=True)

    def evaluate(self, request: ElectronicStructureRequest) -> ElectronicStructureResult:
        self.capabilities.require(request.properties)
        result = self.function(request if self.tensors else request.numpy())
        if isinstance(result, dict):
            result = ElectronicStructureResult(**result)
        if not isinstance(result, ElectronicStructureResult):
            raise TypeError("calculator must return ElectronicStructureResult or a compatible dict")
        return result.validate(request)
