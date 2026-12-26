from __future__ import annotations

from collections.abc import Iterable


class PrioritySpilloverHelper:
    """Build priority-aware fallback routes from selected action and policy order."""

    def __init__(self, enabled: bool = True, mode: str = "selected_then_policy"):
        self.enabled = bool(enabled)
        self.mode = str(mode or "selected_then_policy").strip().lower()

    @staticmethod
    def _unique_actions(actions: Iterable[object]) -> list[int]:
        route = []
        seen = set()
        for action in actions or []:
            try:
                action_int = int(action)
            except (TypeError, ValueError):
                continue
            if action_int in seen:
                continue
            route.append(action_int)
            seen.add(action_int)
        return route

    def build_route(self, context: dict, selected_action: int) -> list[int]:
        policy_order = self._unique_actions((context or {}).get("policy_order", []) or [])
        selected_action = int(selected_action)
        if not self.enabled:
            return [selected_action]
        if self.mode == "priority_dam" and policy_order:
            return policy_order
        if selected_action in policy_order:
            return policy_order[policy_order.index(selected_action):]
        return self._unique_actions([selected_action, *policy_order])
