"""CAPS: smoothness terms on the policy's mean action, added to brax's PPO loss.

Mysore et al., "Regularizing Action Policies for Smooth Control with Reinforcement Learning" (ICRA 2021):
  lam_t * |mu(o_t) - mu(o_t+1)|^2         temporal: consecutive mean actions stay close (within an episode)
  lam_s * |mu(o) - mu(o + eps * N(0, 1))|^2   spatial: nearby observations (normalised units) give nearby actions
mu is the mean action after tanh, in the policy's [-1, 1] action units.

    from catch.smooth_loss import install_caps
    install_caps(0.1, 0.05)    # before ppo.train is called
"""
import jax
import jax.numpy as jnp
from brax.training.agents.ppo import losses as ppo_losses

_original = ppo_losses.compute_ppo_loss


def install_caps(lam_t: float, lam_s: float, eps: float = 0.05) -> None:
    """Replace brax's compute_ppo_loss (read by ppo.train when it builds its loss) with one that adds the CAPS terms.
    Their values are logged as caps_t and caps_s next to the other loss metrics."""

    def loss(params, normalizer_params, data, rng, ppo_network, **kw):
        total, metrics = _original(params, normalizer_params, data, rng, ppo_network, **kw)
        obs, nxt = data.observation, data.next_observation
        if isinstance(obs, dict):
            raise ValueError("CAPS: dict observations (privileged critic) are not supported")
        dist = ppo_network.parametric_action_distribution
        mean = lambda o: jnp.tanh(dist.create_dist(ppo_network.policy_network.apply(normalizer_params, params.policy, o)).loc)
        mu = mean(obs)
        same_episode = data.discount * (1 - data.extras["state_extras"]["truncation"])   # next obs is not a reset
        caps_t = jnp.sum(same_episode[..., None] * (mu - mean(nxt)) ** 2) / (jnp.sum(same_episode) + 1e-6)
        noise = eps * normalizer_params.std * jax.random.normal(jax.random.fold_in(rng, 7), obs.shape)
        caps_s = jnp.mean(jnp.sum((mu - mean(obs + noise)) ** 2, axis=-1))
        total = total + lam_t * caps_t + lam_s * caps_s
        return total, dict(metrics, total_loss=total, caps_t=caps_t, caps_s=caps_s)

    ppo_losses.compute_ppo_loss = loss
