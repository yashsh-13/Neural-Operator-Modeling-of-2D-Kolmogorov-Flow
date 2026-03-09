import wandb
import matplotlib.pyplot as plt
import torch
import numpy as np
from neuralop.models.fno import FNO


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



config = {"project_name" : "toytask wandb"}

wandb.init( 
    project = config["project_name"] , 
    config = config , 
    name = "FNO_Testing_Run" ,
    save_code = True 
)


if torch.cuda.is_available(): device = torch.device("cuda")
else: device = torch.device("cpu")

print("Using device:", device)


data = torch.load("data.pt",weights_only=True)
test_input = data["test_in"]
test_output = data["test_sol"]


model = FNO(
    n_modes=(16,16),
    hidden_channels=64,
    in_channels=2,
    out_channels=2,
    n_layers=4
)

model = model.to(device)


state = torch.load("fno_final.pth", map_location=device)
model.load_state_dict(state)

for id in [0,100,200,300,400,500,600,700,800,900,1000]:
    fig = plot_prediction(id)
    wandb.log({"pred_vs_gt_sample_"+str(id): wandb.Image(fig)})
    plt.close(fig)