import numpy as np
import torch

class EpsilonGreedyPolicy:
    def __init__(self, action_dim, epsilon=1, epsilon_min=0.025, epsilon_decay=0.998):

        #initialize the parameters defining the epsilon greedy policy
        self.action_dim = action_dim
        self.epsilon = 0.05
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        #initialize a uniform probability distribution function
        self.pdf = np.ones(19)
        self.pdf /= self.pdf.sum()

        #intialze a center biased probability distribution function
        self.pdf2 = np.ones(19)
        self.pdf2[8] += 6
        self.pdf2[9] += 6
        self.pdf2[10] += 6
        self.pdf2[11] += 6
        self.pdf2 /= self.pdf2.sum()
    
    #function to get the action. Here uses a scheduler
    def get_action(self, state, q_network, step = 1):
        
        #calculate the current phase
        phase = int(step/9000)

        #during phase % 2 == 0 use AI
        if(phase % 2 == 0):
            
            self.epsilon = 1

            #If there is a list of states and random > 0.05 use the network. Else use the uniform random action.
            if(state and np.random.rand() > 0.05):
                #Apply the epsilon greedy policy
                state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0)
                #predict the q values
                q_network.eval()
                q_values, _ = q_network(state_tensor)

                #get the q values of the last step
                q_value_last_step = q_values[:, -1, :]
                #return the index of the highest q value
                return torch.argmax(q_value_last_step).item()
            else:               
                action_list = np.arange(self.action_dim)
                action = np.random.choice(action_list, p=self.pdf)            
                return action
        else:
            #Calculate the subphase
            sub_phase = phase % 6
            
            #If subphase is 1 perfrom the 3 step pulse. 0.3-0.85-1.0.
            if(sub_phase == 1):
                
                self.epsilon = 3

                if(step % 3 == 0):
                    #apply 0.3 V
                    return 0
                elif(step % 3 == 1):
                    #apply 0.85 V
                    return 11
                else:
                    # apply 1.0 V
                    return 14

            #If subphase is 3 perform a completely random policy
            elif(sub_phase == 3):

                self.epsilon = 4

                #apply random action from uniform policy
                action_list = np.arange(self.action_dim)
                action = np.random.choice(action_list, p=self.pdf)            
                return action
            
            #If subphase is 5 perform a center biased random policy
            else:

                self.epsilon = 5

                #apply random action from policy with preference for actions 0.7-0.85
                action_list = np.arange(self.action_dim)
                action = np.random.choice(action_list, p=self.pdf2)            
                return action

    #Function to change the epsilon, here a scheduler is used and hence epsilon is fixed
    def update_epsilon(self, step):
        self.epsilon = self.epsilon

    #function to adjust the epsilon to a specific value
    def reset_epsilon(self, epsilon):
        self.epsilon = epsilon