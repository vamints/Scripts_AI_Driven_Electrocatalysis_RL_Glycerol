import subprocess, sys, threading, os

command, proc = "", None

#Set parameters to be used during the experiment

#Connectivity data for the instrumment
address = '###.###.###.###'
channel = #

#Set the offset of the reference electrode vs RHE and ohmic drop.
reference_offset = 0
ohmic_drop = int(# - #)

#set the experiment name
experiment_name = '####'

#set the file location of the last network checkpoint
last_checkpoint = "####.pth"

#set the number of hidden units in the LSTM layer
hidden_dim = 64

#Set parameters for the training
sequence_length = 1800
burn_in_window = 600
max_buffer_length = int(36000*1.75)

#set the total steps in a single run. Set the total number of
n_restarts = 50
cycle_length = int(36000*1.75)
min_epsilon = 0.1

#initialize a flag to stop the program
stop_program = False

#Run a loop that no Data files exist for current experiment name. 
for suffix in range(1,n_restarts+1):

    filename = "Data_"+experiment_name+"_"+str(suffix)+".csv"
    
    if os.path.exists(filename):
        print(f'{filename} exists!')
        stop_program = True
    else:
        print(f"{filename} does not exist")

#Create a thread to read command send by the used to the console and forward them to the child process.    
def read_commands():

    global command

    for line in sys.stdin:
        command = line
        proc.stdin.write(command)
        proc.stdin.flush()
        print('Received command: '+ command, flush=True)

#Function to execute the script
def run_script_a(run, address, channel, experiment_name, reference_offset, sequence_length, burn_in_window, max_buffer_length, total_steps, hidden_dim, last_checkpoint, ohmic_drop, min_epsilon):

    global proc 

    proc = subprocess.Popen(
        ["python", "MultiThread_DRQN_Training_19_actions.py",
          str(address), str(channel),
          str(experiment_name)+"_"+str(run),
          str(reference_offset), str(sequence_length),
          str(burn_in_window), str(max_buffer_length),
          str(total_steps), str(hidden_dim), str(last_checkpoint), str(ohmic_drop), str(min_epsilon)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Print output live, but do NOT loop forever
    for line in proc.stdout:
        print("["+str(run)+"]:", line.strip())
        if("Final Checkpoint:" in line.strip()):
            last_checkpoint = line.split(':')[1].strip()
            print(last_checkpoint)

    # Finished normally
    return proc.wait(), last_checkpoint  # 0 = success, other = fail


print('---------------------------------------------------------------------------------------------------------------------')
print('Address: '+address)
print('Channel:' + str(channel))
print('---------------------------------------------------------------------------------------------------------------------')
print('Experiment name: ' + experiment_name)
print('reference_offset: '+str(reference_offset))
print('IR corrected by: '+str(ohmic_drop) + ' ohm (25 left)')
print('---------------------------------------------------------------------------------------------------------------------')
print('sequence length: '+str(sequence_length/10) +' s')
print('burn in window: '+str(burn_in_window/10) +' s')
print('buffer size: ' + str(max_buffer_length/600) +' minutes')
print('number of restarts: ' + str(n_restarts))
print('cycle duration: ' + str(cycle_length/36000))
print('total experiment duration: ' + str(cycle_length*n_restarts/36000) +' h')
print()
print('min epsilon: ' + str(min_epsilon))
print('Network hidden dim: '+str(hidden_dim))
print('---------------------------------------------------------------------------------------------------------------------')

# exit program with error in file name
if(stop_program):
    print('Change file name')
    sys.exit()

#Provide a final check to continue
while True:
    ans = input("Continue? (y/n): ").strip().lower()
    if ans in ("y", "n"):
        break

if ans == "n":
    print('Abort Experiment')
    exit()

#Start thread to read user input and send to child process
threading.Thread(target=read_commands, daemon=True).start()

#Perform the experiments for n_restarts times
for run in range(1, n_restarts + 1):

    if(command.strip().lower() == 'stop'):
        print('Stop command received')
        break
    
    print(f"\nStarting experiment {run}/{n_restarts}")

    #Submit the experiment and get the results and last_checkpoint at the end
    result, last_checkpoint = run_script_a(run, address, channel, experiment_name, reference_offset, sequence_length, burn_in_window, max_buffer_length, cycle_length, hidden_dim, last_checkpoint, ohmic_drop,min_epsilon)
    
    #Schedule the epsilon to decrtease to the minimum value
    min_epsilon = max(min_epsilon-0.05,0.05)
    
    #Break the program if the child experienced a crash
    if result != 0:
        print("Crash on run number ["+str(run)+"]")
        break

print("AI experiment finished")