import torch
import torch.nn as nn

class DRQN(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=32, action_dim=3, num_layers=1):
            super(DRQN, self).__init__()

        #store LSTM size
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.fc1 = nn.Linear(input_dim, 8)
            # initialize the LSTM layer
            self.lstm = nn.LSTM(8, hidden_dim, num_layers, batch_first=True)

            self.fc2 = nn.Linear(hidden_dim, 8)
            self.fc3 = nn.Linear(8, 8)
            self.fc4 = nn.Linear(8, action_dim)

    def forward(self, x, hidden=None):
        '''
        x: (batch_size, seq_len, input_dim)
        hidden: optional initial hidden state (h_0, c_0),
        '''
        # Pass through LSTM
        x = torch.relu(self.fc1(x))
        x, hidden = self.lstm(x, hidden)  # out shape: (batch_size, seq_len, hidden_dim)
        x = torch.relu(self.fc2(x))  # out shape: (batch_size, seq_len, hidden_dim)
        x = torch.relu(self.fc3(x))
        # Get Q-values from the last time step
        q_values = self.fc4(x)  # Use last step output

        return q_values, hidden