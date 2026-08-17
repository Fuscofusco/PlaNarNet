import os
import uproot
import numpy as np
import pandas as pd 
import re 

# =======================
# Data Classification
# =======================
N_events = 2000000
energy_folder = "TeV13p0_22000"
process = "O4"

feed_type = "NormFourMom"  # Options: "NormThreeMom", "FourMom", "NormFourMom", "CylThreeMom"
cut = True  
cut1, cut2, cut3, cut4 = 480e3, 480e3, 480e3, 480e3 # These have to be in GeV 

# I checked that the number of events for the 480e3, 90e3, 90e3, 90e3 cut (where the last cut applies to all
# tailing jets in the event), matches with the number in JetMig (including the leading eta req). 
# They were the same which means that this is working 

truth3_base = "/raid/adisk06/users/fuscomus/Hadronization/TRUTH3/"
xsec_base = "/raid/adisk06/users/fuscomus/Hadronization/CrossSections/"
debug_pt_file = f"/hepusers2/fuscomus/PlaNarNet/Data/TRUTH3/debug_accepted_pts.txt"

tree_name = "CollectionTree"
branches = [
    "AntiKt4TruthDressedWZJetsAux.pt",
    "AntiKt4TruthDressedWZJetsAux.eta",
    "AntiKt4TruthDressedWZJetsAux.phi",
    "AntiKt4TruthDressedWZJetsAux.m",
]
     
n_blocks = 90

# =====================
# Lazy Cross-Section Loader
# =====================
xsec_cache = {}

def read_xsec(file_path):
    if not os.path.exists(file_path):
        return None
    with open(file_path, "r") as f:
        for line in f:
            if "cross" in line.lower():
                match = re.search(r"([0-9]*\.?[0-9]+[eE]?[+-]?[0-9]*)", line)
                if match:
                    return float(match.group(1))
    return None

def get_xsec_lazy(dsid, is_2D, lower, upper):
    """Only reads the cross section file if it hasn't been cached yet."""
    if dsid in xsec_cache:
        return xsec_cache[dsid]
    
    label_str = "2D" if is_2D else "3D"
    xsec_folder = f"mc23_13p0TeV.{dsid}.STRPy8EG_STR_{label_str}_{process}_L_{lower}_U_{upper}.evgen.TXT.e0000"
    xsec_path = f"{xsec_base}{energy_folder}/{xsec_folder}"
    
    xsecs = []
    for j in range(1, 6):
        file_path = f"{xsec_path}/xsec_{j:06d}.txt"
        val = read_xsec(file_path)
        if val is not None:
            xsecs.append(val)
            
    val = np.mean(xsecs) if xsecs else 1.0
    xsec_cache[dsid] = val
    return val

# =======================
# Kinematic Functions
# =======================
def truth3_to_cartesian(pt, eta, phi, mass):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    E = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return px, py, pz, E

def boost_to_com(px, py, pz, E):
    total_px, total_py, total_pz, total_E = np.sum(px), np.sum(py), np.sum(pz), np.sum(E)
    beta = np.array([total_px, total_py, total_pz]) / total_E
    beta2 = np.dot(beta, beta)
    gamma = 1.0 / np.sqrt(1 - beta2)

    boosted = []
    for i in range(len(px)):
        p = np.array([px[i], py[i], pz[i]])
        bp = np.dot(beta, p)
        factor = (gamma - 1) * bp / beta2 - gamma * E[i]
        p_prime = p + factor * beta
        E_prime = gamma * (E[i] - bp)
        boosted.append((p_prime[0], p_prime[1], p_prime[2], E_prime))
    return boosted

def process_single_event(pt, eta, phi, mass, feed_type, cuts, cut1=0, cut2=0, cut3=0, cut4=0):
    """Processes a single event. Returns the feature vector if it passes cuts, else None."""
    jets = sorted(list(zip(pt, eta, phi, mass)), key=lambda x: x[0], reverse=True)[:4]
    if len(jets) < 4:
        return None

    if cuts:
        if jets[0][0] < cut1 or abs(jets[0][1]) > 4: return None
        if jets[1][0] < cut2 or abs(jets[1][1]) > 4: return None
        if jets[2][0] < cut3 or abs(jets[2][1]) > 4: return None
        if jets[3][0] < cut4 or abs(jets[3][1]) > 4: return None

    # --- If all tailing jets get the same cut ---
    # jets_all = sorted(list(zip(pt, eta, phi, mass)), key=lambda x: x[0], reverse=True)

    # if len(jets_all) < 4:
    #     return None

    # if cuts:
    #     # leading jet gets cut1
    #     if jets_all[0][0] < cut1 or abs(jets_all[0][1]) > 3:
    #         return None

    #     # every other jet in the event gets cut4
    #     for jet in jets_all[1:]:
    #         if jet[0] < cut4: # or abs(jet[1]) > 4:
    #             return None

    # # still only feed top 4 jets to the network
    # jets = jets_all[:4]

    px_lab, py_lab, pz_lab, E_lab = [], [], [], []
    for pt_j, eta_j, phi_j, mass_j in jets:
        px, py, pz, E = truth3_to_cartesian(pt_j, eta_j, phi_j, mass_j)
        px_lab.append(px); py_lab.append(py); pz_lab.append(pz); E_lab.append(E)

    boosted = boost_to_com(px_lab, py_lab, pz_lab, E_lab)
    total_E = sum(b[3] for b in boosted)
    event_com = []

    for j in range(4):
        if feed_type == "NormThreeMom":
            px_com, py_com, pz_com, _ = boosted[j]
            norm = np.sqrt(px_com**2 + py_com**2 + pz_com**2)
            if norm > 0:
                px_com /= norm; py_com /= norm; pz_com /= norm
            event_com.extend([px_com, py_com, pz_com])
        elif feed_type == "FourMom":
            event_com.extend(boosted[j])
        elif feed_type == "NormFourMom":
            px_com, py_com, pz_com, E_com = boosted[j]
            norm = np.sqrt(px_com**2 + py_com**2 + pz_com**2)
            px_hat, py_hat, pz_hat = (px_com/norm, py_com/norm, pz_com/norm) if norm > 0 else (0,0,0)
            event_com.extend([px_hat, py_hat, pz_hat, E_com / total_E if total_E > 0 else 0])
        elif feed_type == "CylThreeMom":
            px_com, py_com, pz_com, _ = boosted[j]
            pt_com = np.sqrt(px_com**2 + py_com**2)
            eta_com = np.arcsinh(pz_com / pt_com) if pt_com > 0 else 0
            phi_com = np.arctan2(py_com, px_com)
            event_com.extend([pt_com, eta_com, phi_com])
            
    return event_com

# ==========================================
# Dynamic On-Demand Event Extraction Loop
# ==========================================
def gather_events(is_2D, target_count, cut, cut1=0, cut2=0, cut3=0, cut4=0):
    features, weights, dsids = [], [], []  
    dsid_base = 100000 if is_2D else 100500
    label_str = "2D" if is_2D else "3D"

    debug_mode = "a"   # append, so 2D and 3D both go into same file
    with open(debug_pt_file, debug_mode) as fout_debug:
        fout_debug.write(f"\n===== Starting {label_str} sample =====\n")
        features, weights, dsids = [], [], []  
        dsid_base = 100000 if is_2D else 100500
        label_str = "2D" if is_2D else "3D"
        
        for i in range(n_blocks):
            if len(features) >= target_count:
                break
                
            dsid = dsid_base + i
            lower, upper = f"{20 + i:03d}", f"{20 + i+1:03d}"
            truth3_folder = f"mc23_13p0TeV.{dsid}.STRPy8EG_STR_{label_str}_{process}_L_{lower}_U_{upper}.deriv.DAOD_TRUTH3"
            truth3_path = f"{truth3_base}{energy_folder}/{truth3_folder}"
            
            for j in range(1, 6):
                if len(features) >= target_count:
                    break
                    
                file_path = f"{truth3_path}/DAOD_TRUTH3.{dsid}._{j:06d}.pool.root.1"
                if not os.path.exists(file_path):
                    continue
                    
                try:
                    with uproot.open(file_path + ":" + tree_name) as tree:
                        arrays = tree.arrays(branches, library="np")
                        
                    pt_arr = arrays["AntiKt4TruthDressedWZJetsAux.pt"]
                    eta_arr = arrays["AntiKt4TruthDressedWZJetsAux.eta"]
                    phi_arr = arrays["AntiKt4TruthDressedWZJetsAux.phi"]
                    m_arr = arrays["AntiKt4TruthDressedWZJetsAux.m"]
                    
                    for ev in range(len(pt_arr)):
                        if len(features) >= target_count:
                            break
                            
                        feat = process_single_event(pt_arr[ev], eta_arr[ev], phi_arr[ev], m_arr[ev], feed_type, cut, cut1, cut2, cut3, cut4)
                        if feat is not None:
                            features.append(feat)
                            xsec = get_xsec_lazy(dsid, is_2D, lower, upper)
                            weights.append(xsec)
                            dsids.append(dsid)

                            max_debug_events = 500

                            if len(features) <= max_debug_events:
                                jets_debug = sorted(
                                    list(zip(pt_arr[ev], eta_arr[ev], phi_arr[ev], m_arr[ev])),
                                    key=lambda x: x[0],
                                    reverse=True
                                )

                                pts_GeV = [jet[0] / 1e3 for jet in jets_debug]

                                fout_debug.write(
                                    f"{label_str} DSID={dsid} file={j} event={ev} "
                                    f"nJets={len(jets_debug)} "
                                    f"pT_GeV={pts_GeV}\n"
                                )
                except Exception:
                    continue 
                
    return np.array(features), np.array(weights), np.array(dsids) 

print("Extracting 2D events...")
features_2D, weights_2D, dsids_2D = gather_events(is_2D=True, target_count=N_events, cut=cut, cut1=cut1, cut2=cut2, cut3=cut3, cut4=cut4)
labels_2D = np.ones(features_2D.shape[0])
print(f"Found {features_2D.shape[0]} 2D events (requested {N_events})")

print("Extracting 3D events...")
features_3D, weights_3D, dsids_3D = gather_events(is_2D=False, target_count=N_events, cut=cut, cut1=cut1, cut2=cut2, cut3=cut3, cut4=cut4)
labels_3D = np.zeros(features_3D.shape[0])
print(f"Found {features_3D.shape[0]} 3D events (requested {N_events})")

print ("Done Extracting")

# =======================
# Combine & Save
# =======================
features_all = np.vstack((features_2D, features_3D))
labels_all = np.hstack((labels_2D, labels_3D))
weights_all = np.hstack((weights_2D, weights_3D))
dsids_all = np.hstack((dsids_2D, dsids_3D))  # <-- Combine DSIDs

# Update your assertion guardrail
assert features_all.shape[0] == labels_all.shape[0] == weights_all.shape[0] == dsids_all.shape[0], "Shape mismatch!"

# Setup base columns
if feed_type == "NormThreeMom":
    columns = ["px_hat1", "py_hat1", "pz_hat1", "px_hat2", "py_hat2", "pz_hat2", "px_hat3", "py_hat3", "pz_hat3", "px_hat4", "py_hat4", "pz_hat4"]
elif feed_type == "FourMom":
    columns = ["Px1", "Py1", "Pz1", "E1", "Px2", "Py2", "Pz2", "E2", "Px3", "Py3", "Pz3", "E3", "Px4", "Py4", "Pz4", "E4"]
elif feed_type == "NormFourMom":
    columns = ["px_hat1", "py_hat1", "pz_hat1", "fE1", "px_hat2", "py_hat2", "pz_hat2", "fE2", "px_hat3", "py_hat3", "pz_hat3", "fE3", "px_hat4", "py_hat4", "pz_hat4", "fE4"]
elif feed_type == "CylThreeMom":
    columns = ["pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "pt3", "eta3", "phi3", "pt4", "eta4", "phi4"]

# Append metadata columns cleanly and stack all variables into the final array matrix
# columns.extend(["label", "weight", "dsid"])  
# data = np.column_stack((features_all, labels_all, weights_all, dsids_all))  

columns.extend(["label", "weight"])   
data = np.column_stack((features_all, labels_all, weights_all))   

output_folder = "/hepusers2/fuscomus/PlaNarNet/Data/TRUTH3/"
os.makedirs(output_folder, exist_ok=True)

df = pd.DataFrame(data, columns=columns)

# Enforce integer types for labels and DSIDs so they don't print as floats (e.g., 100000.0)
df["label"] = df["label"].astype(int)
# df["dsid"] = df["dsid"].astype(int)

if cut: 
    df.to_csv(f"{output_folder}/{N_events}_{feed_type}_{cut1/1e3}_{cut2/1e3}_{cut3/1e3}_{cut4/1e3}.csv", index=False)
else:
    df.to_csv(f"{output_folder}/{N_events}_{feed_type}_noCuts.csv", index=False)