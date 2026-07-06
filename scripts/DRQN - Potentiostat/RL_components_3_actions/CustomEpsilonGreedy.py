import numpy as np
import torch

class EpsilonGreedyPolicy:
    def __init__(self, action_dim, epsilon=1, epsilon_min=0.025, epsilon_decay=0.998):

        #initialize the parameters defining the epsilon greedy policy
        self.action_dim = action_dim
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_action(self, state, q_network, step):
        
        #Apply the epsilon greedy policy
        if state and np.random.rand() > self.epsilon:
            #apply the best action. Transfrom the state tensor in the right shape
            state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0)
            #predict the q values
            q_network.eval()
            q_values, _ = q_network(state_tensor)

            q_value_last_step = q_values[:, -1, :]

            #return the index of the highest q value
            return torch.argmax(q_value_last_step).item()
        else:
            # apply random action
            return np.random.randint(self.action_dim)

    def update_epsilon(self, step):
        # update the epsilon according to the policy

        #function for exponential decay
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)