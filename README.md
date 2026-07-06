There are two main folders: Data, and Model. Both will be discussed below. 

--- 

# Data

The /Data/ folder is where the training data is stored. There is a subdirectory for LHE files, /LHEF/, and a subdirectory for TRUTH3 (root) files, /TRUTH3/. 

To get the data, you have to use the scripts `lhe_to_csv.py` and `truth3_to_csv.py`. For the former, make sure you are pulling from the right TRUTH3 files in INPUT_BASE. When you run it, it will ask for how many events you want. This only does three-momenta extraction, so one would have to change it to get different ouputs. As of writiing this, the lhe to csv case needs to be updated to deal with .tar.gz's. As for the latter, the Data Classification part (at the top) allows the user more freedom to choose what kind of jets they are looking for. This file has the option of four different momenta outputs. 

Note: the identifier for the events is 0 for spherical and 1 for planar.

---

# Model

The NN model lives in `planar.py`, in the `PlanarSphericalNN` class. I'd like to believe everything is easy to follow, but I will provide a summary: 

The given dataset is split into $70\%$ training, $15\%$ validation, and $15\%$ test sets (users choice, standard right now). The network architecture consists of fully connected layers with ReLU activations applied to all hidden layers and a linear output layer. The model is trained using binary cross-entropy loss with logits and optimized using Adam with a learning rate of $0.01$ (these are the defaults, can be changed). Training is performed using mini-batches. Early stopping based on validation loss is employed to prevent overfitting, with the best-performing model retained. The performance outputs consists of values such as: the best validation loss, the validation accuracy, the training accuracy, the area under the receiver operating characteristic curve (AUC), and the runtime.

The first step to using this is to generate the different networks that you want to test. Go to `generate_configs.py` and adjust the different grid parameters. Note that hidden_templates accounts for how many hidden layers there are and their sizes. Run [python3 generate_configs.py] to generate the `configs.jsonl` for your run. 

`train.py` is what takes in the configs and the data, and passes it into the NN for training. It also dictates what the outputs will be and look like. The outputs go into the `results` folder with depending on how many hidden layers they have (e.g. HL2, HL3, ...) and then within those folders are further folders for each specific net (net__1, net__2, ...). Right now there are 5 figure outputs, and two json outputs that tell you the network parameters and the results.

Within the results folder is a `summarize_results.py` which reads the json files made and makes a tex table to easily compare each run (I haven't used this in a while so I don't know how useful it is anymore, I just started making my own tables).

This is meant to run on a cluster so use `run_array.slurm` to do that. Within this is the python3 train.py \ command line that allows the user to change what the outputs directory, the input directory of events (name), and if they are looking at LHEF or TRUTH3 (type). 

---

CLUSTER RUNNING:

- conda activate environment  // Whatever envionemnt that has all the requirements from requirements.txt
- python3 generate_configs.py // Change generate configs and run 
- n=$(wc -l < configs.jsonl)  // This is to get how many nodes on the cluster are actually needed
- sbatch --array=1-$n run_array.slurm // Make sure to check run_array.slurm so the ouputs and inputs are what you want

