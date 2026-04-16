## General information 

Right now I have two starting folders: Data, and Model1. 

Data is of course where the training data should be stored. There is an area for pure LHE files and TRUTH3 (root) files. There are also .py scripts for taking the LHEF's and roots and moving them to csv format for the model to use, these are of course `lhe_to_csv.py` and `truth3_to_csv.py`. For this model, the data is the 3-momentum of four particles plus its identifier (0 or 1 for spherical or planar) so each row of the .csv must be structured as such (i.e. 13 values per event).  


### Model

As of writing this, there is only one model, but one can of course make other more complex NNs that take in angle values and whatnot.

`planar.py` is where the NN model lives, in the class PlanarSphericalNN. I'd like to believe everything is easy to follow, but I will provide a summary: 

The dataset given dataset is split into $70\%$ training, $15\%$ validation, and $15\%$ test sets (users choice, standard right now). The network architecture consists of fully connected layers with ReLU activations applied to all hidden layers and a linear output layer. The model is trained using binary cross-entropy loss with logits and optimized using Adam with a learning rate of $0.01$ (these are the defaults, can be changed). Training is performed using mini-batches. Early stopping based on validation loss is employed to prevent overfitting, with the best-performing model retained. The performance outputs consists of values such as: the best validation loss, the validation accuracy, the training accuracy, the area under the receiver operating characteristic curve (AUC), and the runtime.

The first step to using this is to generate the different networks that you want to test. Go to `generate_configs.py` and adjust the different grid parameters. Note that hidden_templates accounts for how many hidden layers there are and their sizes. Run [python3 generate_configs.py] to generate the `configs.jsonl` for your run. 

`train.py` is what takes in the configs, the data, and passes it into the NN for training. It also dictates what the outputs will be and look like. The outputs go into the `results` folder with depending on how many hidden layers they have (e.g. HL2, HL3, ...) and then within those folders are further folders for each specific net (net__1, net__2, ...). Right now there are 5 figure outputs, and two json outputs that tell you the network parameters and the results.

Within the results folder is a `summarize_results.py` which reads the json files made and makes a tex table to easily compare each run.


CLUSTER RUNNING:

- conda activate plannet  // Setup environment
- python3 generate_configs.py // Change generate configs and run 
- n=$(wc -l < configs.jsonl)
- sbatch --array=1-$n run_array.slurm
- squeue -n PNN


