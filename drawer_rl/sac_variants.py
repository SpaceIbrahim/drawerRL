"""v9d: SAC with three changes, all off by default (then it is SB3's SAC.train line for line).

* ``entropy_in_target=False`` -- "SACLite" (Yu, Zhang & Xu 2022, https://arxiv.org/abs/2201.12434): the entropy
  bonus is left out of the critic's TD target and kept only in the actor update.  With it in the target every step
  costs alpha * log pi in the critic's eyes (2.4 per step at sac_v9c's best checkpoint), which an episode that ENDS
  stops paying: ending early (the joint-limit / torque abort) becomes worth more than trying
  (docs/v9c_research.md 2.1-2.2).
* ``actor_warmup_steps`` -- residual RL (Johannink et al. 2019, https://arxiv.org/abs/1812.03201): for the first N
  environment steps only the critic learns (actor and entropy coefficient frozen), so the critic has learned the
  base controller's value before the residual policy starts following it.
* ``ent_coef_max`` -- upper bound on the automatic entropy coefficient (it tripled to 0.68 in sac_v9c).
* ``residual_l2`` -- a pull of the actor toward zero action (= the base controller in residual mode), scaled to the
  critic's magnitude (TD3+BC-style); ``explore_from_policy`` -- no uniformly random actions before learning_starts.

Saved models load with plain ``SAC.load`` (evaluation, deployment); training code that resumes uses this class.
"""
from __future__ import annotations

import math

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F


class SACv9d(SAC):
    def __init__(self, *args, entropy_in_target: bool = True, actor_warmup_steps: int = 0,
                 ent_coef_max: float | None = None, explore_from_policy: bool = False, residual_l2: float = 0.0,
                 **kwargs):
        self.entropy_in_target = bool(entropy_in_target)
        # SB3 acts uniformly at random before learning_starts.  For a residual policy that is the base + random
        # +/- scale; with this the (zero-initialised) policy acts from the first step instead.
        self.explore_from_policy = bool(explore_from_policy)
        # Residual RL: actor loss + residual_l2 * mean|Q| * batch-mean of sum(mean_action^2), a pull toward zero residual (= the base
        # controller) scaled to the critic's magnitude like TD3+BC's (Fujimoto & Gu 2021) behaviour term.  Without it
        # the actor followed a young critic to residuals of +/-0.7 within a few thousand steps (smoke run).
        self.residual_l2 = float(residual_l2)
        self.actor_warmup_steps = int(actor_warmup_steps)
        self.ent_coef_max = None if ent_coef_max in (None, 0) else float(ent_coef_max)
        super().__init__(*args, **kwargs)

    def zero_init_actor_mean(self, log_std: float = -2.0) -> None:
        """Residual RL: start with a residual of zero (the mean head outputs 0) and a small exploration noise (the
        log-std head outputs ``log_std``; SB3's default init gives ~0, i.e. std 1: a residual of +/- the full scale
        on every step).  -2 (std 0.14) is about where SAC's default target entropy (-1 per action) settles."""
        with th.no_grad():
            self.actor.mu.weight.zero_()
            self.actor.mu.bias.zero_()
            if hasattr(self.actor, "log_std") and isinstance(self.actor.log_std, th.nn.Linear):
                self.actor.log_std.weight.zero_()
                self.actor.log_std.bias.fill_(float(log_std))

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.explore_from_policy:
            learning_starts = 0
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        warm = self.num_timesteps < self.actor_warmup_steps
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        log_max = None if self.ent_coef_max is None else math.log(self.ent_coef_max)

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None and not warm:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
                if log_max is not None:
                    with th.no_grad():
                        self.log_ent_coef.clamp_(max=log_max)

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                if self.entropy_in_target:
                    next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            if not warm:
                q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
                min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
                actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
                if self.residual_l2 > 0:          # on the MEAN action: the exploration noise is the entropy term's
                    mean_actions = self.actor(replay_data.observations, deterministic=True)
                    actor_loss = actor_loss + self.residual_l2 * min_qf_pi.abs().mean().detach() \
                        * (mean_actions ** 2).sum(dim=1).mean()   # sum over action dims: what v9d-v11 trained with
                actor_losses.append(actor_loss.item())
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        if actor_losses:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        self.logger.record("train/actor_warmup", float(warm))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
