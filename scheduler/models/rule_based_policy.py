from scheduler.common.policy_utils import masked_random_action
from scheduler.models.base_policy import BasePolicy


class RuleBasedPolicy(BasePolicy):
    """
    Fixed-heuristic baseline: always executes the priority tier-order +
    threshold rule (see common_state.py::_priority_rule_mask), which
    resolves to at most one legal action per decision. This is
    deliberately NOT a learning model -- it exists so a paper/comparison
    can show "hard-coded heuristic" as its own explicit baseline, instead
    of that same heuristic silently standing in for every model's
    evaluation (which is what CommonActionMask used to do before
    use_rule_mask was split out).
    """
    def select_action(self, state, mask=None):
        return masked_random_action(mask, self.action_dim)
