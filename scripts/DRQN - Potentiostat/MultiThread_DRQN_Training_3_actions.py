#import dictionaris
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
import numpy as np
from collections import deque
import random
import time
import threading
import gc
import os
import sys
import pickle
import glob
from queue import Queue, Empty

#import API to connect to instrumment. Not provided
from CustomAPI import CustomAPI

from RL_components_3_actions.CustomDRQN import DRQN
from RL_components_3_actions.CustomEpsilonGreedy import EpsilonGreedyPolicy
from Buffers.CustomBuffer import ReplayBuffer, SuperBuffer

#Collect data from the launch thread

#Instrumment connection data
address = sys.argv[1]
channel = int(sys.argv[2])

#set the experiment name
experiment_name = sys.argv[3]

#Offset of the Reference vs RHE
reference_offset = float(sys.argv[4])

#set the number of hidden units in the LSTM layer
hidden_dim = int(sys.argv[9])

#parameters for the training
sequence_length = int(sys.argv[5])
burn_in_window = int(sys.argv[6])
max_buffer_length = int(sys.argv[7])

#set the total steps of a single experiment
total_steps = int(sys.argv[8])

#set the last checkpoint of the neural network file
last_checkpoint = sys.argv[10]

#set the ohmic drop to start with
ohmic_drop = int(sys.argv[11])

#used to schedule the minimum epsilon that the system reaches
min_epsilon_send = float(sys.argv[12])

#Print details on the experiment that is being started
print('---------------------------------------------------------------------------------------------------------------------')
print('Starting Experiment: ' + experiment_name)
print('---------------------------------------------------------------------------------------------------------------------')
print('Address: '+address)
print('Channel:' + str(channel))
print('---------------------------------------------------------------------------------------------------------------------')
print('reference_offset: '+str(reference_offset))
print('ohmic drop: ' + str(ohmic_drop))
print('---------------------------------------------------------------------------------------------------------------------')
print('sequence length: '+str(sequence_length/10) +' s')
print('burn in window: '+str(burn_in_window/10) +' s')
print('buffer size: ' + str(max_buffer_length/600) +' minutes')
print('cycle duration: ' + str(total_steps/36000))
print()
print('min epsilon: '+str(min_epsilon_send))
print('Network hidden dim: '+str(hidden_dim))
print('Network checkpoint: ' + str(last_checkpoint))
print('---------------------------------------------------------------------------------------------------------------------')

command_queue = Queue()

#Set the thread to collect commands send from the main thread.
def read_commands():
    for line in sys.stdin:
        command_queue.put(line.strip())

#Start the command reading thread
threading.Thread(target=read_commands, daemon=True).start()

#Initialize counter to keep track of the log files
DQRN_checkpoint = 1

#Initialize the API
'''
API functions:
connect_to_potentiostat() -- contect to the instrument
disconnect_potentiostat() -- disconnect the instrument
start_experiment(start_voltage) -- start experiment with a voltage of start_voltage
stop_channel() -- stops the current experiment
apply_potential(voltage, experiment_time, step_counter) - update the applied voltage, extend experiment time and update step counter. returns step_counter + 1 if changing voltage is successful
get_data(csv_file, step_counter) -- get the data and store in csv_file. Returns values for the last voltage, current, time, emergency_stop (boolean flag)
'''
potentiostat_API = CustomAPI(address, channel, reference_offset, ohmic_drop)

#create a stop event
stop_event = threading.Event()

#Define the potentiostat environment.
class PotentiostatEnvironment:
    def __init__(self, file_name):
        
        #Define the action space of the system
        self.action_space = [0.30, 0.85, 1]

        #Store the dimensions of the action dim
        self.action_dim = len(self.action_space)

        #Define the state space, which is the one hot encoded actions and a current, and running mean
        self.state = np.zeros(self.action_dim + 2)
        self.state_dim = len(self.state)

        #reset the running mean
        self.running_mean = 0

        #initialize pulse counter
        self.pulse_counter = 0
        self.last_action = 0

        #set step counter
        self.step_counter = 0

        #create file to store data in
        self.csvfile = open("Data_"+file_name+".csv", "w")
        self.csvfile.write("t (s),Erhe (V),Ew~e (V),Iwe (A),IR Comp (Ohm),Cycle (N)\n")

    #function to reset the mean and step_counter.
    def reset(self):
        #reset the running mean
        self.running_mean = 0

        #reset step counter
        self.step_counter = 0

    #function to stop the experiment
    def stop_experiment(self):
        #get global variables
        global potentiostat_API

        #get final data in a new step
        E, i, t, _ = potentiostat_API.get_data(self.csvfile, self.step_counter + 1)
        
        #close the file
        self.csvfile.close()

        #stop the channel
        potentiostat_API.stop_channel()

    #function to apply a potential to the system.
    def apply_potential(self, action_index, exp_time, sample_frequency = 0.1):
        
        global potentiostat_API, stop_event

        #Convert action from integer to potential
        action = self.action_space[action_index]

        #check if the system pulsed
        if(self.last_action == action_index):
            self.pulse_counter += 1
        else:
            self.pulse_counter = 0
        
        #store the last action
        self.last_action = action_index

        #record data that was generated while the loop was running
        E, i, t, error = potentiostat_API.get_data(self.csvfile, self.step_counter)
        
        #check if there are errors in the data
        if(error):
            stop_event.set()

        #Apply the next potential
        self.step_counter = potentiostat_API.apply_potential(action, int(exp_time), self.step_counter)

        #sleep for sample frequency
        time.sleep(sample_frequency)

        #Get the data generated after applying the new potential
        E, i, t, error = potentiostat_API.get_data(self.csvfile, self.step_counter)
        
        #check if there are errors in the data
        if(error):
            stop_event.set()
            
        #calculate the new running mean
        self.running_mean = 0.95 * self.running_mean + 0.05 * i

        #calculate the reward
        reward = self.running_mean + max(0, self.running_mean - 1) * 2
        
        #calculate the penalty for repeating an action more than 10 times in a row
        penalty_factor = max(0.0, min(1.0, 1 - 0.05 * (self.pulse_counter - 10)))
        reward *= penalty_factor

        #update the current state
        self.state = np.zeros(self.action_dim+2)
        
        self.state[action_index] = 1
        self.state[self.state_dim-2] = i
        self.state[self.state_dim-1] = self.running_mean

        #get the applied rounded potential for logging purpose.
        E = float(self.action_space[action_index])

        return self.state, reward, E, i, self.running_mean, t

    #function to get the current state of the system
    def get_current_state(self):
        return self.state

#Class for a trainable DRQN system
class trainableDRQNSystem():
    def __init__(self, file_name, state_dim, hidden_dim, action_dim, gamma = 0.95, learning_rate = 1e-4):

        #initialize the q_network
        self.q_network = DRQN(state_dim, hidden_dim, action_dim)

        #initialize the target network
        self.target_network = DRQN(state_dim, hidden_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())

        #cache the weights for quick access
        self.cached_weights = self.q_network.state_dict()
        
        self.learning_rate = learning_rate

        #initialize the optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

        self.gamma = gamma

        #initiate a list to store losses
        self.loss_log = deque(maxlen=1000)
        self.loss_log_file = open('Loss_log_'+file_name+".csv", "w")


    #define the soft update function that updates the target network with the q network parameters
    def soft_update(self, tau):
        for target_param, source_param in zip(self.target_network.parameters(),  self.q_network.parameters()):
            target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)

    #define a single training step
    def training_step(self, replay_buffer, batch_size, sequence_window = 60, burn_in_window = 59):

        #get the global start_time
        global start_time

        #set the network to trainable
        self.q_network.train()

        # Sample a batch from the replay buffer
        batch = replay_buffer.sample(batch_size, sequence_window)

        states, actions, rewards, next_states, running_means = zip(*batch)

        #extract the values from the batch
        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(np.array(actions), dtype=torch.int64)
        rewards = torch.tensor(np.array(rewards), dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        running_means = torch.tensor(np.array(running_means), dtype=torch.float32)

        #remove burn in window from the rewards and actions tensors
        rewards = rewards[:, (burn_in_window):]
        actions = actions[:, (burn_in_window):]

        #set the target network to eval.            
        self.target_network.eval()

        # calculate the burn in of the q_network
        with torch.no_grad():
            _, hidden = self.q_network(states[:, :burn_in_window, :])

        #calculate the q_values with the burned in hidden state
        q_values, _ = self.q_network(states[:, (burn_in_window):, :], hidden)

        #get the q_values of the next states reusing the hidden layer
        next_q_values = None

        #calculate the next_q_values using the target network
        with torch.no_grad():  # Added to avoid computing unnecessary gradients
            next_q_values, _ = self.target_network(next_states)  # Shape: (batch_size, action_dim)

        #remove the burn in window
        next_q_values = next_q_values[:, (burn_in_window):, :]

        #calculate the next_q_values using the online network
        with torch.no_grad():
            next_q_values_online, _ = self.q_network(next_states)

        #remove burn_in window        
        next_q_values_online = next_q_values_online[:, (burn_in_window):, :]

        #choose actions based on the highest Q values
        max_actions = next_q_values_online.argmax(2)

        #get the q values predicted for these values using the target network
        next_q_values = next_q_values.gather(2, max_actions.unsqueeze(2)).squeeze(2)

        # Compute target Q-value (Bellman equation)
        target_q_value = rewards + (self.gamma * next_q_values)

        # Compute Huber Loss
        loss_fn = torch.nn.SmoothL1Loss()

        #calculate the q values for the taken actions
        predicted_q_value = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)

        #calculate the loss
        loss = loss_fn(predicted_q_value, target_q_value.detach())

        #Do a back propagation
        self.optimizer.zero_grad()
        loss.backward()

        #add gradient clipping to avoid exploiding gradients
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)

        #step the optimizer and scheduler
        self.optimizer.step()

        #update the target network
        self.soft_update(0.005)

        #get the current time relative to start
        current_time = time.time() - start_time

        #store the loss in the log
        self.loss_log.append([current_time, loss.item()])

        #update the loss log file        
        self.loss_log_file.write(f"{current_time},{loss.item()}\n")
        self.loss_log_file.flush()

        #cache the weights
        self.cached_weights = self.q_network.state_dict()
        return

    #function to get the current weights
    def get_current_weights(self):
        return self.cached_weights

    #function to get the loss log
    def get_loss_log(self):
        return np.array(self.loss_log.copy())

    #function to load the last checkpoint. As the system is designed to run on CPU, the torch.device is set to CPU. Can be modified to be GPU compatible
    def load_checkpoint(self, file_path):
        checkpoint = torch.load(file_path, map_location=torch.device('cpu'))
        self.q_network.load_state_dict(checkpoint)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.cached_weights = self.q_network.state_dict()
        print('\nCheckpoint load succesfull', flush = True)
    
    #function to finish writing in the loss log file
    def stop_training_log(self):
        self.loss_log_file.close()
    
    #function to freeze layers after pretraining.
    def freeze_layers(self):

        for param in self.q_network.lstm.parameters():
            param.requires_grad = False
        
        self.optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.q_network.parameters()), lr=self.learning_rate)

        print('Layers Frozen Succesfull', flush = True)

#class of the deployed DRQN
class deployedDRQNSystem():
    def __init__(self, state_dim, hidden_dim, action_dim, epsilon=1, epsilon_min=0.025, epsilon_decay=0.997):
        #initialize the q_network
        self.q_network = DRQN(state_dim, hidden_dim, action_dim)

        #initialize the epsilon greedy policy
        self.epsilon_greedy_policy = EpsilonGreedyPolicy(action_dim,epsilon,epsilon_min,epsilon_decay)

    #function to update weights of the online DRQN
    def update_weights(self, parameters):
        self.q_network.load_state_dict(parameters)

    #function to request the best action. Takes a state vector as input.
    def get_action(self, state, step = 1):
        return self.epsilon_greedy_policy.get_action(state, self.q_network, step)   
    
    #function to update the epsilon value. Step is used in case a time dependent function is used
    def update_epsilon(self, step):
        self.epsilon_greedy_policy.update_epsilon(step)

    #function to get the current epsilon value
    def get_epsilon(self):
        return self.epsilon_greedy_policy.epsilon

#class to have a experiment log stored in memory for data visualization
class experimentLog():
    def __init__(self, file_name):
        #initialize the log
        self.log = deque(maxlen=1000)
        self.log_file = open(file_name+".csv", "w")

    def add_observation(self,observation):
        #add an observation to the log
        self.log.append(observation)
        self.log_file.write(",".join(map(repr, observation))+"\n")
        self.log_file.flush()

    def get_log(self):
        #return log
        return np.array(self.log.copy())

    def stop_log(self):
        self.log_file.close()

#Thread functions
def write_buffer_thread_function(total_steps = 54000, wait_time = 0.1, epsilon_update_frequency = 50, start_voltage = 0.3, burn_in_window = 60):

  #initalize the global parameters
    global replay_buffer, trainable_DRQN_system, deployed_DRQN_system, environement, experiment_log, stop_event, start_time, experiment_name, potentiostat_API

    #Start the experiment
    potentiostat_API.start_experiment(start_voltage)

    #initialize counters to verify the connection
    t = 0
    connection_counter = 0

    #get the aquisition loop
    for step in range(total_steps):

        #terminate if stop event takes place for manual termination
        if stop_event.is_set():
            break

        try:
            #update the deployed DRQN weights
            deployed_DRQN_system.update_weights(trainable_DRQN_system.get_current_weights())

            #get last state transitions
            state_list = replay_buffer.get_last_states_transitions(burn_in_window)
            state = environement.get_current_state()

            #get the action
            action = deployed_DRQN_system.get_action(state_list, step)

            #execute the actions
            next_state, reward, E, i, running_mean, t = environement.apply_potential(action, t)

            #get current time from start time
            current_time = time.time() - start_time

            #update the log
            line_to_log = [(step + 1), current_time, E, i, reward, running_mean, deployed_DRQN_system.get_epsilon(), t]
            experiment_log.add_observation(line_to_log)

            #verify if the connection is interrupted
            if(t == 0):
                print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + " - Experiment closed? or Connection lost!!!!!")
                connection_counter += 1
            
            if(connection_counter > 5):
                stop_event.set()    

            #store the experience in the replay buffer. Store only after 120 steps to stabilize the running_mean
            if(step > 120):
                replay_buffer.add((state, action, reward, next_state, running_mean))

            #update epsilon
            if(step % epsilon_update_frequency == 0 and step > 600):
                deployed_DRQN_system.update_epsilon(step)
            
            #save a checkpoint of the neural network every hour.
            if(step % 36000 == 0):
                store_checkpoint()
        except:
            print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + " - Exception in Writing Thread. Connection Lost !!!!")
            stop_event.set() 

    #stop the experiment
    environement.stop_experiment()
    experiment_log.stop_log()

    #stop all threads once the loop is finished
    stop_event.set()
    store_checkpoint()

    #Reduce the replay buffer memory usage
    replay_buffer.clear_memory()

    #Store the light replay buffer version in the folder Current_Buffers for reuse in the next run
    with open(f"Current_Buffers/"+str(experiment_name)+".pkl", "wb") as f:
        pickle.dump(replay_buffer, f)

    print(f"Finished", flush=True)

def training_thread_function(batch_size, sequence_window = 60, burn_in_window = 59, max_buffers = 10):

  #initalize the global parameters
    global replay_buffer, trainable_DRQN_system, environement, stop_event

    #Get all buffer files in the directories
    try:
        current_buffer_files = glob.glob("Current_Buffers/*.pkl")
        old_buffer_files = glob.glob("Old_Buffers/*.pkl")
    except:
        current_buffer_files = []
        old_buffer_files = []
        
    #initialize the list of buffer files
    buffer_files = []

    #get the buffer files from the current experiment
    if(len(current_buffer_files) >= max_buffers):
        buffer_files = random.sample(current_buffer_files, max_buffers)
    else:
        for file in current_buffer_files:
            max_buffers -= 1
            buffer_files.append(file)

    #get the buffer files from the previous runs        
    if(len(old_buffer_files) >= max_buffers):
        extra_files = random.sample(old_buffer_files, max_buffers)
        for file in extra_files:
            max_buffers -= 1
            buffer_files.append(file)
    else:
        for file in old_buffer_files:
            max_buffers -= 1
            buffer_files.append(file)
    
    #load the long term buffer.
    long_term_buffer = SuperBuffer(buffer_files)

    print('Long Term Buffer Succesfully Loaded')
    for file in buffer_files:
        print('File in Long Term Buffer: '+file)

  #train without breaks
    while not stop_event.is_set():
        #verify that the buffer is large enough
        if((replay_buffer.size() - sequence_window) >= max((600 - sequence_window), batch_size)):
            
            # 10 % of the samples is taken from the old, long term buffer. Reset is taken from the recent buffer
            if(np.random.rand() < 0.1 and long_term_buffer.check_exists()):
                trainable_DRQN_system.training_step(long_term_buffer, batch_size = batch_size, sequence_window = sequence_window, burn_in_window = burn_in_window)
            else:
                trainable_DRQN_system.training_step(replay_buffer, batch_size = batch_size, sequence_window = sequence_window, burn_in_window = burn_in_window)
        elif long_term_buffer.check_exists():
            trainable_DRQN_system.training_step(long_term_buffer, batch_size = batch_size, sequence_window = sequence_window, burn_in_window = burn_in_window)
        else:
            time.sleep(5)
    trainable_DRQN_system.stop_training_log()
    print("Training Thread Finished", flush=True)

#Store a checkpoint of the neural network
def store_checkpoint():
    global experiment_name, deployed_DRQN_system, DQRN_checkpoint, last_checkpoint
    torch.save(deployed_DRQN_system.q_network.state_dict(), experiment_name + "_DRQN_weights_"+str(DQRN_checkpoint)+".pth")
    print('\n' + time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Checkpoint '+str(DQRN_checkpoint)+' stored')
    last_checkpoint = experiment_name + "_DRQN_weights_"+str(DQRN_checkpoint)+".pth"
    DQRN_checkpoint += 1

#Visualization Thread
#auxilary function to draw the figure
def draw_figure(fig, axes, ax_twin):
  #get the global parameters
    global experiment_log, trainable_DRQN_system, total_steps
    #initialize the figure

    #plt.subplots_adjust(hspace=1)

    #get the experiment log
    log = experiment_log.get_log()

    #extract the data for plotting
    y_steps = log[:, 0] * 100 / total_steps
    x_time = log[:, 1]
    y_potential = log[:, 2]
    y_current = log[:, 3]
    y_reward = log[:, 4]
    y_running_mean = log[:, 5]
    y_epsilon = log[:, 6]

    #get the training log
    training_log = trainable_DRQN_system.get_loss_log()

    #initialize the data for the training loss
    x_training_step_time = []
    y_training_loss = []
    x_training_steps = []

    y_training_step_experiment = np.zeros(len(x_time))

    #extract the data for plotting
    if(training_log.size > 0):
        x_training_step_time = training_log[:, 0]
        y_training_loss = training_log[:, 1]
        y_training_steps = np.arange(len(y_training_loss)) * 100 / total_steps

        #interpolate the y_training steps to the same step as the experiment
        y_training_steps = np.interp(x_time, x_training_step_time, y_training_steps)

        #calculate the derivative
        y_dtraining_step_dt = np.gradient(y_training_steps, x_time)

        #get the dstep/dt
        y_dstep_dt = np.gradient(y_steps, x_time)

        #calculate the number of training steps per experiment step
        y_training_step_experiment = y_dtraining_step_dt / y_dstep_dt

        #perform a smoothening function
        for z in range(1, len(y_training_step_experiment)):
            y_training_step_experiment[z] = 0.99 * y_training_step_experiment[z - 1] + 0.01 * y_training_step_experiment[z]


    #plot new data
    axes[0, 0].plot(x_time, y_epsilon, color = 'blue')
    axes[1, 0].plot(x_time, y_running_mean, color = 'blue')
    axes[2, 0].plot(x_training_step_time, y_training_loss, color = 'blue')

    #plot the number of steps done during training
    ax_twin.plot(x_time, y_training_step_experiment, color = 'red')

    axes[0, 1].plot(x_time, y_steps, color = 'blue')
    axes[1, 1].plot(x_time[-200:], y_potential[-200:], color = 'blue')
    axes[2, 1].plot(x_time[-200:], y_current[-200:], color = 'blue')


    #set the labels to the axes
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Epsilon')

    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Charge Transfer Rate\n(Rolling Mean)')

    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].set_ylabel('Training Loss')

    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Steps (%)')

    ax_twin.set_ylabel('Training step\nper Experiment step')
    ax_twin.yaxis.set_label_position('right')

    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Potential (V)')

    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].set_ylabel('Current (mA)')

    return

def visualize_single_image():
    
    #initialize the global parameters
    global experiment_log, trainable_DRQN_system, stop_event

    #initalize the empty figure and axis
    fig, axes = plt.subplots(3, 2, figsize=(18, 6))

    #create the twin ax
    ax_twin = axes[0, 1].twinx()

    #initiate a final draw at the end of the training
    draw_figure(fig, axes, ax_twin)

    #save image
    fig.savefig('temp_log.png')

#Start the threads

#initialize the global parameters
environement = PotentiostatEnvironment(experiment_name)

#get the input and output shapes from the environment
state_dim = environement.state.shape[0]
action_dim = environement.action_dim

#initialize the two parallel DRQN systems
deployed_DRQN_system = deployedDRQNSystem(state_dim, hidden_dim, action_dim, epsilon=0.3, epsilon_min=min_epsilon_send, epsilon_decay=0.997)
trainable_DRQN_system = trainableDRQNSystem(experiment_name, state_dim, hidden_dim, action_dim, gamma=0.995, learning_rate=1e-3)

if(os.path.exists(last_checkpoint)):
    trainable_DRQN_system.load_checkpoint(last_checkpoint)
    #trainable_DRQN_system.freeze_layers()

#initialize the replay buffer and log
replay_buffer = ReplayBuffer(buffer_size=max_buffer_length, sequence_length=sequence_length, burn_in=burn_in_window)
experiment_log = experimentLog('Experiment_Log_'+experiment_name)

#create the threads
training_thread = threading.Thread(target=training_thread_function, args=(1, sequence_length, burn_in_window))
writing_thread = threading.Thread(target=write_buffer_thread_function, kwargs={"total_steps": total_steps, "wait_time": 0.1, "epsilon_update_frequency": 30, "start_voltage": 0.3, "burn_in_window": sequence_length})

#connect to the instrumment
potentiostat_API.connect_to_potentiostat()

print('Staring Threads', flush=True)

#Initialize the starting time
start_time = time.time()   

#Disable the garbage collector to reduce random overhead spikes
import gc
gc.disable()

#start the threads
training_thread.start()
writing_thread.start()

print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Threads started', flush=True)

#Loop to execute commands send by the parent thread.
#Commands: stop, draw, report. stop -> stops the program completely. draw or report -> create a drawing of the current data and store in a temporary figure

while not stop_event.is_set():
    try:
        cmd = command_queue.get_nowait()
        if cmd == 'stop':   
            print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Terminating program', flush=True)
            stop_event.set()
        elif cmd == 'draw' or cmd == 'report':
            print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Image Visualizing', flush=True)
            try:
                visualize_single_image()
                print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Image Visualized', flush=True)

            except:
                print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Failed to make Image', flush=True)
        else:
            print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Command not recognized', flush=True)
    except Empty:
        pass
    time.sleep(2)

time.sleep(5)

#Shut down the experiment
print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Disconnecting Unit', flush=True)

#Disconnect instrument
potentiostat_API.disconnect_potentiostat()
print(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())) + ' - Programm succesfully finished', flush=True)

#Send the last checkpoint to be reused by the parent program
print('Final Checkpoint: ' + last_checkpoint)

#Exit with error if the reference disconnected during the experiment to prevent reboots.
if(potentiostat_API.overload_counter > 10):
    sys.exit(1)