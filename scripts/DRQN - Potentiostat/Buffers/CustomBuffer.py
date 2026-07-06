import numpy as np
from collections import deque
import pickle

#create a buffer class
class Buffer:
    def __init__(self, buffer_size, sequence_length, burn_in = 200):
        #Initialize the deque arrays that will store the state-action-reward-state transitions.
        self.buffer_size = buffer_size
        self.states = deque(maxlen=buffer_size)
        self.actions = deque(maxlen=buffer_size)
        self.rewards = deque(maxlen=buffer_size)
        self.next_states = deque(maxlen=buffer_size)
        self.running_mean = deque(maxlen=buffer_size)

        #calculate the maximum number of preassembled sequences to store.
        sequence_buffer_length = int((buffer_size - sequence_length + 1) / burn_in ) + 1

        #initialize the deques to create a preassembled sequence
        self.states_current_sequence = deque(maxlen=sequence_length)
        self.actions_current_sequence = deque(maxlen=sequence_length)
        self.rewards_current_sequence = deque(maxlen=sequence_length)
        self.next_states_current_sequence = deque(maxlen=sequence_length)
        self.running_mean_current_sequence = deque(maxlen=sequence_length)

        #initialize the deque to store preassembled sequence
        self.sequences = deque(maxlen=sequence_buffer_length)
        self.sequence_length = sequence_length

        self.burn_in = burn_in
        self.counter = burn_in

    #function to add an observation
    def add(self, experience):
        #Add a single state-action-reward-state transition to the replay buffer.
        self.states.append(np.array(experience[0], dtype=np.float32))
        self.actions.append(np.array(experience[1], dtype=np.int8))
        self.rewards.append(np.array(experience[2], dtype=np.float32))
        self.next_states.append(np.array(experience[3], dtype=np.float32))
        self.running_mean.append(np.array(experience[4], dtype=np.float32))

        #Add the same data to the sequence deques
        self.states_current_sequence.append(np.array(experience[0], dtype=np.float32))
        self.actions_current_sequence.append(np.array(experience[1], dtype=np.int8))
        self.rewards_current_sequence.append(np.array(experience[2], dtype=np.float32))
        self.next_states_current_sequence.append(np.array(experience[3], dtype=np.float32))
        self.running_mean_current_sequence.append(np.array(experience[4], dtype=np.float32))

        #check that the preassembled sequence deque is full
        if(len(self.states_current_sequence) == self.states_current_sequence.maxlen):
            
            #if counter > burn in, assemble the entire sequence and store in its deque. Used to accelerate sampling during training. Reset the counter
            if(self.counter >= self.burn_in):
                self.sequences.append((np.array(self.states_current_sequence.copy()),
                                    np.array(self.actions_current_sequence.copy()),
                                    np.array(self.rewards_current_sequence.copy()),
                                    np.array(self.next_states_current_sequence.copy()),
                                    np.array(self.running_mean_current_sequence.copy())))
                self.counter = 0
            else:
                self.counter += 1

    #function to sample the batch
    def sample_batch(self, batch_size, window_size):

        batch = []

        #if the size equals to the preassembled sequences sample from these. 
        if(window_size == self.sequence_length):

            #Get the possible starting indexes of the batches
            start_indices = np.random.randint(0, len(self.sequences), size=batch_size)

            for n, index in enumerate(start_indices):
                batch.append(self.sequences[index])

        else:
              #Get the possible starting indexes of the batches
            number_of_sequences = len(self.states) - window_size + 1

              #Get the indices where to start the batches
            start_indices = np.random.randint(0, number_of_sequences, size=batch_size)

              #Fill the batch
            for index in start_indices:
                batch.append((np.stack([self.states[i] for i in range(index, index + window_size)]),
                         np.stack([self.actions[i] for i in range(index, index + window_size)]),
                         np.stack([self.rewards[i] for i in range(index, index + window_size)]),
                         np.stack([self.next_states[i] for i in range(index, index + window_size)]),
                         np.stack([self.running_mean[i] for i in range(index, index + window_size)])))

        return batch

  #get the number of possible sequences
    def get_number_sequences(self, window_size):
        return max(0, len(self.states) - window_size + 1)

  #get the total number of elements
    def get_size(self):
        return len(self.states)

  #get the max possible size
    def max_size(self):
        return self.states.maxlen

  #get the element that is going to be deleted with the next append
    def get_overflowing_experience(self):
        return [self.states[0], self.actions[0], self.rewards[0], self.next_states[0], self.running_mean[0]]

  #get the best running mean in the buffer
    def get_best_running_mean(self):
        return max(self.running_mean)

  #get the best running mean in the buffer
    def get_best_reward(self):
        return max(self.rewards)
    
    #clear the deques with the continuous observations and leave just the sequences deque
    def clear_memory(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.running_mean.clear()
        self.states_current_sequence.clear()
        self.actions_current_sequence.clear()
        self.rewards_current_sequence.clear()
        self.next_states_current_sequence.clear()
        self.running_mean_current_sequence.clear() 

#create a replay buffer super class allowing to have multiple buffers in it.
class ReplayBuffer:
    def __init__(self, buffer_size, sequence_length = 30, burn_in = 1):

        self.recent_buffer = Buffer(buffer_size, sequence_length, burn_in)
        #store best mean
        self.best_running_mean = 0
        self.max_reward = 1

    #add observation
    def add(self, experience):
    #append the new experience to the short term buffer
        self.recent_buffer.add(experience)

    #get the best reward and running mean in quick access
        self.max_reward = self.recent_buffer.get_best_reward()
        self.best_running_mean = self.recent_buffer.get_best_running_mean()

    #sample a batch with size (window_size)
    def sample(self, batch_size, window_size):

      #fill batch with data from the recent buffer
        batch = self.recent_buffer.sample_batch(batch_size, window_size)
        return batch
    
    #get the length of the buffer
    def size(self):
        return self.recent_buffer.get_size()

    #get bet observation
    def get_best_running_mean(self):
        return self.best_running_mean

    #get the best reward obtained
    def get_max_reward(self):
        return self.max_reward

    #get the latest series of transitions
    def get_last_states_transitions(self, window):
        return list(self.recent_buffer.next_states)[-window:]
    
    #clear the memory
    def clear_memory(self):
        self.recent_buffer.clear_memory()

#A super buffer class that contains sequences from multiple replay buffers.
class SuperBuffer:
    def __init__(self, buffer_files):
        self.sequences = []
        
        #open a replay buffer stored as pickle
        for file in buffer_files:
            with open(file, 'rb') as fp:
                buffer = pickle.load(fp)
                
                #append a sequence from the replay buffer to the super buffer
                for seq in buffer.recent_buffer.sequences:
                    self.sequences.append(seq)

    #Copy of the function as in Replay Buffer, but it can only sample preassembled sequences.               
    def sample(self, batch_size, window_size):
        
        batch = []
        
        start_indices = np.random.randint(0, len(self.sequences), size=batch_size)
        
        for n, index in enumerate(start_indices):
            batch.append(self.sequences[index])
    
        return batch
    
    #Check that the Buffer is not empty
    def check_exists(self):
        return len(self.sequences) > 0
                      