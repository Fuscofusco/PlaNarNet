import os
import uproot
import numpy as np
import pandas as pd 
import glob

N_events = 10     

base = "/hepusers2/fuscomus/Hadronization/Analysis/ROOT/Data/"
energy_folder = "TeV13p0_"
process = "2to4"
DR_folder = "DR110"

base_path = f"{base}{energy_folder}/{process}/{DR_folder}/"

root_file = f"{DR_folder}_hadd.root"

file = uproot.open(f"{base_path}{root_file}")
tree = file["CollectionTree"]

arrays = tree.arrays(
    ["AntiKt4TruthDressedWZJetsAux.pt",
     "AntiKt4TruthDressedWZJetsAux.eta",
     "AntiKt4TruthDressedWZJetsAux.phi",
     "AntiKt4TruthDressedWZJetsAux.m"],
    entry_start=0,
    entry_stop=10000    # Read a chunck
)

pt  = arrays["AntiKt4TruthDressedWZJetsAux.pt"]
eta = arrays["AntiKt4TruthDressedWZJetsAux.eta"]
phi = arrays["AntiKt4TruthDressedWZJetsAux.phi"]
m   = arrays["AntiKt4TruthDressedWZJetsAux.m"]

# now randomly pick N_events from this chunk
rng = np.random.default_rng(42)
indices = rng.choice(len(pt), size=N_events, replace=False)

pt  = pt[indices]
eta = eta[indices]
phi = phi[indices]
m   = m[indices]
# --------------------------------------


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

    rng = np.random.default_rng(seed=42)  # For reproducibility
    n_total = len(pt)
    n_use = min(N_events, n_total)
    indices = rng.choice(n_total, size=n_use, replace=False) 

    for i in indices:
        jets = list(zip(pt[i], eta[i], phi[i], mass[i]))
        jets = [j for j in jets if abs(j[1]) < 2.5]  # First apply eta cut
        jets = sorted(jets, key=lambda x: x[0], reverse=True)[:n_jets] # Then order by pT and take leading n_jets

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

output_folder = f"/hepusers2/fuscomus/PlaNarNet/Data/TrainingData/4jet_T3/{energy_folder}/{process}/{DR_folder}/"
os.makedirs(output_folder, exist_ok=True)

df = pd.DataFrame(data, columns=columns)
df.to_csv(f"{output_folder}/truth3_test.csv", index=False)