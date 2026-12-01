"""AnchorCredit numerical core; distributed integration is a separate adapter."""

from .routing import route_credit, select_components

__all__ = ["route_credit", "select_components"]
