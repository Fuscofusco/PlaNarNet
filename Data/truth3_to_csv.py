import os
import uproot
import numpy as np
import pandas as pd 
import glob

# file = uproot.open("file.root")
# tree = file["CollectionTree"]
# print(tree.keys()) # Inspect branches

base = "/hepusers2/fuscomus/PlaNarNet/Data/TRUTH3/"
energy_folder = "TeV13p0"
dimension = "3D"
process = "2to2"

# Maybe it could be good to generate randomly. Will think about later
# random_DSID = np.random.choice([500, 589], size=1)[0]
# random_lower = np.random

DSID = 100500
truth3_folder = f"mc23_13p0TeV.{DSID}.STRPy8EG_STR_{dimension}_L_020_U_021.deriv.DAOD_TRUTH3"
base_path = f"{base}{energy_folder}/{dimension}/{process}/{truth3_folder}/"

files = [
    base_path + "DAOD_TRUTH3.100500._01.pool.root.1",
    # base_path + "DAOD_TRUTH3.100500._02.pool.root.1",
    # base_path + "DAOD_TRUTH3.100500._03.pool.root.1",
]

tree_name = "CollectionTree"

arrays = uproot.concatenate(
    [f + ":" + tree_name for f in files],
    [
        "AntiKt4TruthDressedWZJetsAux.pt",
        "AntiKt4TruthDressedWZJetsAux.eta",
        "AntiKt4TruthDressedWZJetsAux.phi",
        "AntiKt4TruthDressedWZJetsAux.m",
    ],
    library="np"
)  

pt  = arrays["AntiKt4TruthDressedWZJetsAux.pt"]
eta = arrays["AntiKt4TruthDressedWZJetsAux.eta"]
phi = arrays["AntiKt4TruthDressedWZJetsAux.phi"]
m   = arrays["AntiKt4TruthDressedWZJetsAux.m"]


def truth3_to_cartesian(pt, eta, phi, mass):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    E = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return px, py, pz, E

def boost_to_com(px, py, pz, E):
    # Calculate the total momentum and energy
    total_px = np.sum(px)
    total_py = np.sum(py)
    total_pz = np.sum(pz)
    total_E = np.sum(E)

    beta = np.array([total_px, total_py, total_pz]) / total_E
    beta2 = np.dot(beta, beta)
    gamma = 1.0 / np.sqrt(1 - beta2)

    boosted = []

    for i in range(len(px)):
        p = np.array([px[i], py[i], pz[i]])
        E_i = E[i]

        bp = np.dot(beta, p)

        factor = (gamma - 1) * bp / beta2 - gamma * E_i
        p_prime = p + factor * beta
        E_prime = gamma * (E_i - bp)

        boosted.append((p_prime[0], p_prime[1], p_prime[2], E_prime))

    return boosted

def get_leading_jets(pt, eta, phi, mass, n_jets=4):
    features_lab = []
    features_com = []

    for i in range(len(pt)):
        jets = list(zip(pt[i], eta[i], phi[i], mass[i]))

        # Sort by pT and list in descending order, then take the top n_jets
        # I wonder if sorting by mass holds any merit
        jets = sorted(jets, key=lambda x: x[0], reverse=True)[:n_jets]

        # Build all 4-vectors first 
        px_lab, py_lab, pz_lab, E_lab = [], [], [], []
        for pt_j, eta_j, phi_j, mass_j in jets:
            px, py, pz, E = truth3_to_cartesian(pt_j, eta_j, phi_j, mass_j)
            px_lab.append(px)
            py_lab.append(py)
            pz_lab.append(pz)
            E_lab.append(E)

        # Compute CoM boost once per event 
        boosted = boost_to_com(px_lab, py_lab, pz_lab, E_lab)

        event_lab = []
        event_com = []

        for j in range(n_jets):
            if j < len(jets):
                # Lab 
                event_lab.extend([px_lab[j], py_lab[j], pz_lab[j]])  # Add px, py, pz, E

                # Then need to apply a boost to get into CoM
                px_com, py_com, pz_com, _ = boosted[j]
                norm = np.sqrt(px_com**2 + py_com**2 + pz_com**2)
                if norm > 0:
                    px_com /= norm
                    py_com /= norm
                    pz_com /= norm
                event_com.extend([px_com, py_com, pz_com])  # Add px, py, pz, E

            else:
                event_lab.extend([0, 0, 0])  # Pad with zeros if fewer than n_jets
                event_com.extend([0, 0, 0])  

        features_lab.append(event_lab)
        features_com.append(event_com)

    return np.array(features_lab), np.array(features_com)

features_lab, features_com = get_leading_jets(pt, eta, phi, m)

# Doesn't matter if flaot or int, needs to be float for BCEWithLogitsLoss anyways
labels = np.zeros(len(features_com))  

columns = [
    "px1", "py1", "pz1",
    "px2", "py2", "pz2",
    "px3", "py3", "pz3",
    "px4", "py4", "pz4",
    "label"
]

data = np.hstack((features_com, labels.reshape(-1, 1)))

output_folder = f"/hepusers2/fuscomus/PlaNarNet/Data/TrainingData/TRUTH3/{energy_folder}/{dimension}/{process}/"
os.makedirs(output_folder, exist_ok=True)

df = pd.DataFrame(data, columns=columns)
df.to_csv(f"{output_folder}/truth3_test.csv", index=False)