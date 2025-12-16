import copy, time
from pathlib import Path
import utils.common_utils as cu
import numpy as np
import torch
import torch.nn.functional as F

from .agent_base import BaseAgent
from .ddpg_utils import Policy, Critic, ReplayBuffer
from .ddpg_agent import DDPGAgent

def to_numpy(tensor):
    return tensor.cpu().numpy().flatten()

class DDPGExtension(DDPGAgent):

    ## Your code starts here. ######
    # You need to override the update method to implement the DDPG with extensions.
    # You can modify other functions of the base class if needed.

    def __init__(self, config=None):
        super(DDPGExtension, self).__init__(config)
        self.name = 'ddpg_extension'
        self.N = 5
        
    def calculate_target(self, batch):
        with torch.no_grad():
            rewards = batch.reward
            next_state = batch.next_state
            not_done = batch.not_done

            exp_buffer = deque()
            discounted_rewards = rewards.clone()
            q_target_values = self.q_target(next_state, self.pi_target(next_state))

            for idx in range(rewards.shape[0]):
                discounted_reward = rewards[idx].item()
                exp_buffer.append(
                    (batch.state[idx], batch.action[idx], batch.reward[idx], batch.next_state[idx], batch.not_done[idx])
                )

                if len(exp_buffer) >= self.N:
                    state_0, action_0, reward_0, next_state_0, not_done_0 = exp_buffer.popleft()
                    gamma = self.gamma
                    discounted_reward = reward_0.item()

                    for _, _, r_i, _, _ in list(exp_buffer)[:self.N]:
                        discounted_reward += gamma * r_i.item()
                        gamma *= self.gamma

                    scaling_factor = (self.gamma - 1) / (gamma - 1)
                    discounted_reward = scaling_factor * discounted_reward
                    idx = idx - self.N + 1
                    discounted_rewards[idx] = discounted_reward

            target_Q = discounted_rewards + self.gamma * not_done * q_target_values

            return target_Q
