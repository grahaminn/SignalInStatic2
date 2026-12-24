import torch

from EnsembleDQN import VotingAgent


class EpisodeHeadAgent(VotingAgent):
    """Follow one uniformly sampled head per episode."""

    name = "One head per episode"

    def begin_training(self, max_episodes: int) -> None:
        super().begin_training(max_episodes)
        self.heads_by_episode = self.random_state.randint(self.n_heads, size=max_episodes)

    @torch.inference_mode()
    def select_action(self, encoded_state: torch.Tensor, episode: int) -> int:
        votes = self.record_votes(self.network(encoded_state[None]), episode)
        return int(votes[self.heads_by_episode[episode]])
