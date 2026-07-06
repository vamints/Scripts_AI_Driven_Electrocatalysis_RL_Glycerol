import torch
import torch.nn as nn

class DRQN(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, action_dim=19, num_layers=2):
        super(DRQN, self).__init__()
        #store LSTM size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        #initialize the LSTM layer
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
        #initalize a norm layer
        self.layer_norm = nn.LayerNorm(hidden_dim)

        #initalize the linear layer 2
        self.fc2 = nn.Linear(hidden_dim, 64)

        #initialize the linear layer 3
        self.fc3 = nn.Linear(64, 64)
        
        #initialize the dueling heads        
        self.value = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, action_dim)


    def forward(self, x, hidden=None):
        """
        x: (batch_size, seq_len, input_dim)
        hidden: optional initial hidden state (h_0, c_0)
        """

        # Pass through LSTM
        #x = torch.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden) # out shape: (batch_size, seq_len, hidden_dim)
        
        x = self.layer_norm(x)
            
        x = torch.relu(self.fc2(x))  # out shape: (batch_size, seq_len, hidden_dim)
        x = torch.relu(self.fc3(x)) # out shape: (batch_size, seq_len, hidden_dim)

        val = self.value(x) 
        adv = self.advantage(x)
        q_values = val + (adv - adv.mean(dim=-1, keepdim=True))

        return q_values, hidden
    