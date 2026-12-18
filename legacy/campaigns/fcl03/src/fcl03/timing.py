"""Campaign deadlines shared by training, evaluation and export."""
from dataclasses import dataclass

TIER_B_MINUTES = 1.0
TIER_C_MINUTES = 3.5


@dataclass(frozen=True)
class CampaignBudget:
    session_minutes: float

    @property
    def train_stop(self):
        return min(615.0, self.session_minutes - 45.0)

    @property
    def final_stop(self):
        return min(648.0, self.session_minutes - 12.0)

    def skip_strategic(self, scheduled, eval_minutes, token_rate):
        return scheduled == 375 and (eval_minutes > 28 or (
            token_rate is not None and token_rate < 2500))

    def start_final(self, minute, final_start):
        return (self.session_minutes - minute >= 15
                and minute < min(642.0, self.session_minutes - 18, final_start + 33)
                and minute < self.final_stop)

    def candidate_deadline(self, minute, final_start):
        return min(minute + 7.5, self.final_stop, final_start + 33.0)
