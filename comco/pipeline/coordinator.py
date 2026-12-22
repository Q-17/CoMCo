from __future__ import annotations

from dataclasses import dataclass

from comco.core.state import BlackboardState
from comco.agents.match_agent import MatchAgent
from comco.agents.control_agent import ControlAgent
from comco.agents.rerank_agent import RerankAgent


@dataclass
class CoordinatorConfig:
    rounds: int = 3


class Coordinator:
    def __init__(self, cfg: CoordinatorConfig, match: MatchAgent, control: ControlAgent, rerank: RerankAgent):
        self.cfg = cfg
        self.match = match
        self.control = control
        self.rerank = rerank

    def run(self, state: BlackboardState) -> BlackboardState:
        for r in range(self.cfg.rounds):
            state.round_idx = r

            self.match.run(state)
            self.control.run(state)
            self.rerank.run(state)
            self.match.run(state)

            if state.stop:
                break


        self.control.refresh_scores(state)
        return state
