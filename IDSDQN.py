import torch

from EnsembleDQN import VotingAgent


class IDSDQNAgent(VotingAgent):
    """Minimise the archived IDS estimate of squared regret per unit of information."""

    name = "IDS-DQN"
    rho = 1.0
    n_stds = 1.0

    def select_action_ids(self, q: torch.Tensor) -> torch.Tensor:
        mean = q.mean(dim=1)                    # [B, A]
        var = q.var(dim=1, correction=0)        # [B, A], spread across heads
        std = var.sqrt()
        regret = (mean + self.n_stds * std).max(dim=-1, keepdim=True)[0] - (mean - self.n_stds * std)
        info_gain = torch.log1p(var / self.rho) + 1e-5
        return (regret.square() / info_gain).argmin(dim=-1)

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        q = self.network(encoded_state[None])
        self.record_votes(q, episode)
        return int(self.select_action_ids(q).item())
