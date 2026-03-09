import wandb
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as polate
import numpy as np
from neuralop.losses.data_losses import LpLoss
from neuralop.models.fno import FNO


def plot_prediction(real,pred):

    real=real.cpu().numpy()[0]
    pred=pred.cpu().numpy()[0]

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
    name = "Resolution_Testing_Run" ,
    save_code = True 
)


if torch.cuda.is_available(): device = torch.device("cuda")
else: device = torch.device("cpu")

print("Using device:", device)


data = torch.load("data.pt",weights_only=True)
test_input = data["test_in"]
test_output = data["test_sol"]


model = FNO(
    n_modes=(24,24),
    hidden_channels=96,
    in_channels=2,
    out_channels=2,
    n_layers=6
)

model = model.to(device)

wandb.log({
    "n_modes": (24,24),
    "hidden channels": 96,
    "in_channels": 2,
    "out_channels": 2,
    "n_layers": 6
    })


state = torch.load("fno_final.pth", map_location=device)
model.load_state_dict(state)

mse_loss = torch.nn.MSELoss()
rel_l2_loss = LpLoss(d=2, p=2)

model.eval()

sample_inp=test_input[2000:2001].to(device)
sample_out=test_output[2000:2001].to(device)

inp_32 = polate.interpolate(sample_inp,size=(32,32),mode='bilinear',align_corners=False)
inp_128 = polate.interpolate(sample_inp,size=(128,128),mode='bilinear',align_corners=False)

with torch.no_grad():

    pred_32=model(inp_32)
    pred_128=model(inp_128)

pred_32_64=polate.interpolate(pred_32,size=(64,64),mode='bilinear',align_corners=False)
pred_128_64=polate.interpolate(pred_128,size=(64,64),mode='bilinear',align_corners=False)

rel_l2_32=rel_l2_loss(pred_32_64,sample_out).item()
rel_l2_128=rel_l2_loss(pred_128_64,sample_out).item()

mse_32 = mse_loss(pred_32_64,sample_out).item()
mse_128 = mse_loss(pred_128_64,sample_out).item()

wandb.log({
    "32 x 32 MSE Loss" : mse_32,
    "128 x 128 MSE Loss" : mse_128,
    "32 x 32 Relative L2 loss" : rel_l2_32,
    "128 x 128 Relative L2 loss" : rel_l2_128
})

print("32 x 32, MSE="+str(round(mse_32,5))+", RelL2="+str(round(rel_l2_32,5)))
print("128 x 128, MSE="+str(round(mse_128,5))+", RelL2="+str(round(rel_l2_128,5)))


wandb.log({
    "pred_vs_gt_32": plot_prediction(sample_out,pred_32_64),
    "pred_vs_gt_128": plot_prediction(sample_out,pred_128_64)
})

print("Resolution Test completed.")
