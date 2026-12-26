from scheduler.common.common_action import ACTION_CLOUD


class CommonActionMask:
    """
    Builds the mask actually handed to a policy's select_action(). Real
    learners use the priority-aware learning_mask: it preserves feasible
    choices but can enforce hard class domains, such as URLLC being limited
    to local/MEC/UAV_BS. use_rule_mask=True switches to the stricter
    rule_mask for the standalone rule_based baseline.
    """
    def __init__(self, action_dim=5, use_rule_mask=False):
        self.action_dim = int(action_dim)
        self.use_rule_mask = bool(use_rule_mask)

    def build(self, context):
        context = context or {}
        source = "rule_mask" if self.use_rule_mask else "learning_mask"
        base = [int(x) for x in context.get(source, [])]
        if not base:
            base = [int(x) for x in context.get("capacity_mask", [])]
        if len(base) < self.action_dim:
            base.extend([0] * (self.action_dim - len(base)))
        base = base[: self.action_dim]
        if sum(base) == 0:
            if context.get("hard_allowed_tiers"):
                return base
            base[ACTION_CLOUD] = 1
        return base
