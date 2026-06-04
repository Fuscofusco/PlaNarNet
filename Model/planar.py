import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import copy
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score


def make_MLP(structure):
    size_of_network = list(structure.values()) 
    # print(len(size_of_network))
    # print(size_of_network)
    layers = []
    for i in range(len(size_of_network)-1):
        # print(f"Layer {i}: {size_of_network[i]} -> {size_of_network[i+1]}")
        layers.append(nn.Linear(size_of_network[i], size_of_network[i+1]))
    # print(layers)
    return layers

def apply_ReLU(layers):
    for i in range(len(layers)-1): # Leave out the output layer
        layers[i] = nn.Sequential(layers[i], nn.ReLU(), nn.Dropout(0.2)) # Dropout is new addition. Hides some nodes in training process for better generalization
    # print(layers)
    return layers


class PlanarSphericalNN(nn.Module):
    """
    Label: 0=spherical, 1=planar
    """
    # Retrieve all components for the NN 
    def __init__(self, structure, criterion, optimizer_class, learn_rate, X_tensor, y_tensor, w_tensor=None,
                 epochs=10000, train_frac=0.7, val_frac=0.15, shuffle=True, random_seed=None,
                 threshold=0.5, batch_size=1024, val_interval=1, device=None):
        super().__init__()

        # === Make the MLP layers based on the provided structure ===
        self.mlp = make_MLP(structure)
        self.mlp = apply_ReLU(self.mlp)
        self.mlp = nn.ModuleList(self.mlp)

        # === Training components ===
        self.criterion = criterion
        if self.criterion is None:
            raise ValueError("You need to provide a valid loss function. Examples: nn.BCEWithLogitsLoss()")
        
        self.optimizer_class = optimizer_class
        self.lr = learn_rate
        if self.optimizer_class is not None:
            self.optimizer = optimizer_class(self.parameters(), lr=learn_rate)
        else:
            raise ValueError("You need to provide a valid optimizer class. Examples: optim.SGD, optim.Adam")

        # === Data structure ===
        self.epochs = epochs
        self.threshold = threshold
        self.batch_size = batch_size
        self.val_interval = val_interval
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_weights = w_tensor is not None
        
        if X_tensor is None or y_tensor is None:
            raise ValueError("Data (X_tensor, y_tensor) must be provided to the model.")  

        # Ensure that the data are tensors
        if not isinstance(X_tensor, torch.Tensor):
            X_tensor = torch.tensor(X_tensor, dtype=torch.float32)
        if not isinstance(y_tensor, torch.Tensor):
            y_tensor = torch.tensor(y_tensor, dtype=torch.float32)

        if w_tensor is not None and not isinstance(w_tensor, torch.Tensor):
            w_tensor = torch.tensor(w_tensor, dtype=torch.float32)

        if X_tensor.shape[0] != y_tensor.shape[0]:
            raise ValueError("Number of samples in X_tensor and y_tensor must be the same.")

        # Split into train/val/test
        n_samples = X_tensor.shape[0]
        n_train = int(n_samples * train_frac)
        n_val = int(n_samples * val_frac)
        n_test = n_samples - n_train - n_val

        gen = torch.Generator()
        if random_seed is not None:
            gen.manual_seed(random_seed)

        indices = torch.randperm(n_samples, generator=gen) if shuffle else torch.arange(n_samples)
        self.X_train = X_tensor[indices[:n_train]]
        self.y_train = y_tensor[indices[:n_train]]
        self.X_val = X_tensor[indices[n_train:n_train+n_val]] if n_val > 0 else None
        self.y_val = y_tensor[indices[n_train:n_train+n_val]] if n_val > 0 else None
        self.X_test = X_tensor[indices[n_train+n_val:]] if n_test > 0 else None
        self.y_test = y_tensor[indices[n_train+n_val:]] if n_test > 0 else None

        self.w_train = w_tensor[indices[:n_train]] if self.use_weights else None
        self.w_val   = w_tensor[indices[n_train:n_train+n_val]] if self.use_weights else None
        self.w_test  = w_tensor[indices[n_train+n_val:]] if self.use_weights else None

        # Move data to device
        self.X_train, self.y_train = self.X_train.to(self.device), self.y_train.to(self.device)
        if self.X_val is not None:
            self.X_val, self.y_val = self.X_val.to(self.device), self.y_val.to(self.device)
        if self.X_test is not None:
            self.X_test, self.y_test = self.X_test.to(self.device), self.y_test.to(self.device)

        # Create DataLoaders for batching
        if self.use_weights:
            self.train_loader = DataLoader(
                TensorDataset(self.X_train, self.y_train, self.w_train),
                batch_size=self.batch_size,
                shuffle=True
            )
        else:
            self.train_loader = DataLoader(
                TensorDataset(self.X_train, self.y_train),
                batch_size=self.batch_size,
                shuffle=True
            )

        # Create DataLoaders for batching
        if self.use_weights:
            self.val_loader = DataLoader(
                TensorDataset(self.X_val, self.y_val, self.w_val),
                batch_size=self.batch_size,
                shuffle=False
            ) if self.X_val is not None else None
        else:
            self.val_loader = DataLoader(
                TensorDataset(self.X_val, self.y_val),
                batch_size=self.batch_size,
                shuffle=False
            ) if self.X_val is not None else None

    # ===========================
    # Forward pass
    # ===========================
    def forward(self,x):
        for layer in self.mlp: 
            x = layer(x)
        return x

    # ===========================
    # Train + validate (mini-batch)
    # ===========================
    def train_and_validate(self):
        train_losses, train_accs = [], []
        val_losses, val_accs = [], []

        best_val_loss = float('inf')
        best_val_acc = 0
        best_state = None
        best_epoch = 0

        val_loss_smooth = None
        alpha = 0.9
        min_delta = 1e-4

        patience = 50
        counter = 0
        counter_store = []

        for epoch in range(self.epochs):
            # print(f"Epoch {epoch+1}/{self.epochs}")
            self.train()
            epoch_loss = 0
            correct = 0
            total = 0

            # --- Mini-batch training ---
            for batch in self.train_loader:
                # 1. Unpack the batch first
                if self.use_weights:
                    X_batch, y_batch, w_batch = batch
                    w_batch = w_batch.to(self.device)
                else:
                    X_batch, y_batch = batch

                # 2. Now it's safe to move features and labels to the device
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self(X_batch)
                
                # 3. Compute weighted vs unweighted loss
                if self.use_weights:
                    # Note: Requires criterion=nn.BCEWithLogitsLoss(reduction="none")
                    loss = self.criterion(logits, y_batch)
                    loss = (loss.squeeze() * w_batch.squeeze()).mean()
                else:
                    loss = self.criterion(logits, y_batch)
                    
                loss.backward()
                self.optimizer.step()

                # Stats
                epoch_loss += loss.item() * X_batch.size(0)
                probs = torch.sigmoid(logits)
                preds = (probs > self.threshold).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

            train_loss = epoch_loss / total
            train_acc = correct / total
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # --- Validation every val_interval epochs ---
            if (epoch % self.val_interval == 0) and (self.X_val is not None):
                print(f"  At epoch {epoch+1}", flush=True) 
                self.eval()
                val_loss_total, val_correct, val_total = 0, 0, 0
                all_val_probs = []
                with torch.no_grad():
                    for batch in self.val_loader:
                        # Fixed unpacking bug for validation here too
                        if self.use_weights:
                            X_batch, y_batch, w_batch = batch
                            w_batch = w_batch.to(self.device)
                        else:
                            X_batch, y_batch = batch
                        
                        X_batch = X_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        
                        logits = self(X_batch)
                        
                        if self.use_weights:
                            loss = self.criterion(logits, y_batch)
                            loss = (loss.squeeze() * w_batch.squeeze()).mean()
                        else:
                            loss = self.criterion(logits, y_batch)
                            
                        val_loss_total += loss.item() * X_batch.size(0)

                        probs = torch.sigmoid(logits)
                        preds = (probs > self.threshold).float()
                        val_correct += (preds == y_batch).sum().item()
                        val_total += y_batch.size(0)
                        all_val_probs.append(probs)

                val_loss = val_loss_total / val_total
                val_acc = val_correct / val_total

                # Smooth validation loss
                if val_loss_smooth is None:
                    val_loss_smooth = val_loss
                else:
                    val_loss_smooth = alpha * val_loss_smooth + (1 - alpha) * val_loss

                val_losses.append(val_loss)
                val_accs.append(val_acc)

                # Early stopping
                if val_loss < best_val_loss - min_delta:
                    best_val_loss = val_loss
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(self.state_dict())
                    counter = 0
                    best_epoch = epoch
                else:
                    counter += 1
                counter_store.append(counter)

                if counter >= patience:
                    print(f"Early stopping at epoch {epoch}.")
                    break

        # --- Load best state for evaluation ---
        if best_state is not None:
            self.load_state_dict(best_state)

        self.eval()
        with torch.no_grad():
            # Training metrics
            train_logits_best = self(self.X_train)
            train_probs_best = torch.sigmoid(train_logits_best)
            train_preds_best = (train_probs_best > self.threshold).float()
            train_acc_best = (train_preds_best == self.y_train).float().mean().item()

            # Validation metrics
            if self.X_val is not None:
                val_logits_best = self(self.X_val)
                val_probs_best = torch.sigmoid(val_logits_best)
                val_preds_best = (val_probs_best > self.threshold).float()
                val_acc_best = (val_preds_best == self.y_val).float().mean().item()
                cm = confusion_matrix(self.y_val.cpu(), val_preds_best.cpu())
                auc = roc_auc_score(self.y_val.cpu().numpy().ravel(), val_probs_best.cpu().numpy().ravel())
            else:
                val_probs_best = val_preds_best = val_acc_best = cm = auc = None

        return {
            "training": {
                "train_losses": train_losses,
                "train_accs": train_accs,
                "train_probs": train_probs_best,
                "train_acc": train_acc_best,
            },
            "validation": {
                "val_losses": val_losses,
                "val_accs": val_accs,
                "val_probs": val_probs_best,
                "val_labels": self.y_val,
                "val_acc": val_acc_best,
                "counter": counter_store,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
            },
            "final": {
                "confusion_matrix": cm,
                "auc": auc,
            }
        }

    # ===========================
    # Test
    # ===========================
    def test_model(self):
        self.eval()
        with torch.no_grad():
            logits = self(self.X_test)
            probs = torch.sigmoid(logits)
            preds = (probs > self.threshold).float()
            acc = (preds == self.y_test).float().mean()

        print('Test Accuracy:', acc.item())
        return acc.item()