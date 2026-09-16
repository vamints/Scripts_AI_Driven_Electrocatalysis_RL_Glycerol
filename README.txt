The scripts are supporting to: AI-Driven Electrocatalysis: Reinforcement Learning-Based Control and Theoretical Modeling of the Glycerol Oxidation Reaction

The preprint is available on ChemRxiv, https://chemrxiv.org/doi/full/10.26434/chemrxiv-2025-kxg13/v2 (DOI:10.26434/chemrxiv-2025-kxg13/v2)

The datasets are available via Zenodo, https://zenodo.org/records/21035955, (DOI:10.5281/zenodo.21035955)

Structure of the Repository:

scripts
├── AI Model (Scripts Associated with the training and evaluation of the RNN models)
│   ├── AI Model Evalutation.ipynb (Script to perform simulations of entire experiments and populate the folder experiment_simulations)
│   ├── AI Model Training.ipynb (Script to train the RNN AI Model)
│   ├── Analyze Checkpoints.ipynb (File to evaluate the performance of all cross validation losses and populate performance_summary.csv)
│   └── Preprocess Data.ipynb (Script to preprocess data and assemble the buffers)
├── DRQN - Potentiostat (Scripts associated with performing the RL experiment in the laboratory)
│   ├── Buffers (Folder with the class for the buffer)
│   ├── RL_components (Folder with the classes for the DRQN and the Epsilon Greedy Policy)
│   ├── LaunchAI.py (Main program that launches the AI experiment and governs its auto-reboot)
│   └── MultiThread_DRQN_Training.py (The program that does the experiment, called from LauchAI)
├── DRQN - Simulator (Scripts associated with simulating the RL experiment using an offline model)
│   ├── DRQN Training Simulation Kinetic Model.ipynb (Simulated experiment with DRQN on the Kinetic Model Simulator Sandbox) 
│   ├── Training Simulator Perfect Pulse.ipynb (Numerical solver for the ideal pulse on the Kinetic Model Simulator Sandbox) 
└── Figures (Folder with multiple ipynb for different Figures in the Main Manuscript and SI)

