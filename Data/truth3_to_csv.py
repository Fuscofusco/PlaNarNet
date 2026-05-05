import os
import uproot
import numpy as np
import pandas as pd 
import glob

# file = uproot.open("file.root")
# tree = file["CollectionTree"]
# print(tree.keys()) # Inspect branches

N_events = 100000

base = "/raid/adisk06/users/fuscomus/Hadronization/TRUTH3/"
energy_folder = "TeV13p0_22000"
dimension = "3D"
process = "O4"
lower = "020"
upper = "021"

DSID = 100500
truth3_3D_folder = f"mc23_13p0TeV.100500.STRPy8EG_STR_3D_{process}_L_{lower}_U_{upper}.deriv.DAOD_TRUTH3"
truth3_2D_folder = f"mc23_13p0TeV.100000.STRPy8EG_STR_2D_{process}_L_{lower}_U_{upper}.deriv.DAOD_TRUTH3"
base_3D_path = f"{base}{energy_folder}/{truth3_3D_folder}/"
base_2D_path = f"{base}{energy_folder}/{truth3_2D_folder}/"

files_2D = [
    base_2D_path + "DAOD_TRUTH3.100000._000001.pool.root.1",
    base_2D_path + "DAOD_TRUTH3.100000._000002.pool.root.1",
    base_2D_path + "DAOD_TRUTH3.100000._000003.pool.root.1",
    base_2D_path + "DAOD_TRUTH3.100000._000004.pool.root.1",
    base_2D_path + "DAOD_TRUTH3.100000._000005.pool.root.1",
]

files_3D = [
    base_3D_path + "DAOD_TRUTH3.100500._000001.pool.root.1",
    base_3D_path + "DAOD_TRUTH3.100500._000002.pool.root.1",
    base_3D_path + "DAOD_TRUTH3.100500._000003.pool.root.1",
    base_3D_path + "DAOD_TRUTH3.100500._000004.pool.root.1",
    base_3D_path + "DAOD_TRUTH3.100500._000005.pool.root.1",
]

tree_name = "CollectionTree"

branches = [
    "AntiKt4TruthDressedWZJetsAux.pt",
    "AntiKt4TruthDressedWZJetsAux.eta",
    "AntiKt4TruthDressedWZJetsAux.phi",
    "AntiKt4TruthDressedWZJetsAux.m",
]

arrays_2D = uproot.concatenate(
    [f + ":" + tree_name for f in files_2D],
    branches,
    library="np"
)  

arrays_3D = uproot.concatenate(
    [f + ":" + tree_name for f in files_3D],
    branches,
    library="np"
)  

# pt  = arrays["AntiKt4TruthDressedWZJetsAux.pt"]
# eta = arrays["AntiKt4TruthDressedWZJetsAux.eta"]
# phi = arrays["AntiKt4TruthDressedWZJetsAux.phi"]
# m   = arrays["AntiKt4TruthDressedWZJetsAux.m"]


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

# ============
# 2D Events 
# ============

pt_2D  = arrays_2D["AntiKt4TruthDressedWZJetsAux.pt"][:N_events]
eta_2D = arrays_2D["AntiKt4TruthDressedWZJetsAux.eta"][:N_events]
phi_2D = arrays_2D["AntiKt4TruthDressedWZJetsAux.phi"][:N_events]
m_2D   = arrays_2D["AntiKt4TruthDressedWZJetsAux.m"][:N_events]

features_lab_2D, features_com_2D = get_leading_jets(pt_2D, eta_2D, phi_2D, m_2D)

# Doesn't matter if flaot or int, needs to be float for BCEWithLogitsLoss anyways
labels_2D = np.ones(len(features_com_2D))  

# ============
# 3D Events 
# ============

pt_3D  = arrays_3D["AntiKt4TruthDressedWZJetsAux.pt"][:N_events]
eta_3D = arrays_3D["AntiKt4TruthDressedWZJetsAux.eta"][:N_events]
phi_3D = arrays_3D["AntiKt4TruthDressedWZJetsAux.phi"][:N_events]
m_3D   = arrays_3D["AntiKt4TruthDressedWZJetsAux.m"][:N_events]

features_lab_3D, features_com_3D = get_leading_jets(pt_3D, eta_3D, phi_3D, m_3D)

# Doesn't matter if flaot or int, needs to be float for BCEWithLogitsLoss anyways
labels_3D = np.zeros(len(features_com_3D))  

# ============
# Combine 
# ============

features_all = np.vstack((features_com_2D, features_com_3D))
labels_all = np.hstack((labels_2D, labels_3D))

columns = [
    "px1", "py1", "pz1",
    "px2", "py2", "pz2",
    "px3", "py3", "pz3",
    "px4", "py4", "pz4",
    "label"
]

data = np.hstack((features_all, labels_all.reshape(-1, 1)))

output_folder = f"/hepusers2/fuscomus/PlaNarNet/Data/TRUTH3/"
os.makedirs(output_folder, exist_ok=True)

df = pd.DataFrame(data, columns=columns)
df.to_csv(f"{output_folder}/{N_events}_events.csv", index=False)

# print(df.head())
print(f"\nSaved {len(df)} total events")
print(f"2D events: {len(labels_2D)}")
print(f"3D events: {len(labels_3D)}")