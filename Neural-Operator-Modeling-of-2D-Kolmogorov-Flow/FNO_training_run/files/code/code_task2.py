#IMPORTS

import os
import torch
import wandb
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from neuralop.models.fno import FNO
from neuralop.losses.data_losses import LpLoss
from neuralop.utils import count_model_params


#FUNCTION DEFINITIONS

def evaluate_model():

    model.eval()
    mse_vals = []
    rel_vals = []

    with torch.no_grad():

        for xb, yb in test_loader:

            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            mse_vals.append(mse_loss( pred , yb ).item())
            rel_vals.append(rel_l2_loss( pred , yb ).item())

    return float(np.mean(mse_vals)), float(np.mean(rel_vals))


def plot_prediction(index):

    model.eval()
    inp = test_input[index:index+1].to(device)

    with torch.no_grad():

        pred = model(inp).cpu().numpy()[0]

    real = test_output[index].cpu().numpy()
    fig, axs = plt.subplots( 2 , 3 , figsize = (12, 6) )
    fields = [ real[0] , pred[0] , np.abs( pred[0] - real[0] ) , real[1] , pred[1] , np.abs(pred[1] - real[1]) ]
    titles = ["Real x", "Pred x", "Error x", "Real y", "Pred y", "Error y"]

    for ax, f, t in zip( axs.ravel() , fields , titles ):

        im = ax.imshow( f , origin = "lower" , cmap = "coolwarm" )
        ax.set_title( t )
        plt.colorbar( im , ax = ax )

    plt.tight_layout()

    return fig


#WANDB CONFIG

config = {"project_name" : "toytask wandb"}

wandb.init( 
    project = config["project_name"] , 
    config = config , 
    name = "FNO_Training_Run" ,
    save_code = True 
)


#GPU SHIFTING

if torch.cuda.is_available(): device = torch.device("cuda")
else: device = torch.device("cpu")

print("Using device:", device)


#LOAD DATASET

data = torch.load("data.pt",weights_only=True)

train_input  = data["train_in"].float()
train_output = data["train_sol"].float()
test_input   = data["test_in"].float()
test_output  = data["test_sol"].float()

wandb.log({
    "num_train_samples": train_input.shape[0],
    "num_test_samples": test_input.shape[0],
    "spatial_resolution": train_input.shape[-1]
})

train_ds = TensorDataset(train_input, train_output)
test_ds  = TensorDataset(test_input, test_output)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

wandb.log({
    "training_batch_size": 16,
    "test_batch_size": 32,
    "number_of_epochs": 20,
    "visuallise every M epochs": 5
})


#FNO MODEL

model = FNO(
    n_modes=(16,16),
    hidden_channels=64,
    in_channels=2,
    out_channels=2,
    n_layers=4
)

model = model.to(device)
num_params = count_model_params(model)

wandb.log({
    "n_modes": (16,16),
    "hidden channels": 64,
    "in_cahnnels": 2,
    "out_channels": 2,
    "n_layers": 4,
    "parameter_count": num_params})

print("FNO Parameter Count:", num_params)


#OPTIMIZATION

mse_loss = torch.nn.MSELoss()
rel_l2_loss = LpLoss(d=2, p=2)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


#TRAIN

best_rel = 1e9

for epoch in range(1, 21):

    model.train()
    train_losses = []

    for xb, yb in train_loader:

        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = mse_loss(pred, yb)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    avg_train_loss = float(np.mean(train_losses))
    test_mse, test_rel = evaluate_model()

    wandb.log({
        "epoch": epoch,
        "train_mse": avg_train_loss,
        "test_mse": test_mse,
        "test_relative_L2": test_rel,
        "learning_rate": optimizer.param_groups[0]["lr"],
    })

    print("Epoch "+str(epoch)+": Train MSE="+str(round(avg_train_loss,5))+", Test MSE="+str(round(test_mse,5))+", Test RelL2="+str(round(test_rel,5)))

    if test_rel < best_rel:
        best_rel = test_rel
        torch.save(model.state_dict(), "fno_best.pth")
        wandb.log({"best_model_saved": True})

    
    # Intermediate Visualization (every M=5 epochs)

    if epoch % 5 == 0:
        fig = plot_prediction(0)
        wandb.log({"pred_vs_gt_epoch_"+str(epoch): wandb.Image(fig)})
        plt.close(fig)

#SAVE
torch.save(model.state_dict(), "fno_final.pth")
wandb.log({"final_model_saved": True})

print("Training completed.")
