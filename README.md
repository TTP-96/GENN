# GENN
A U(1) 2D lattice-gauge equivariant CNN (inspired by the L-CNN architecture introduced by Favoni et al. in 10.1103/PhysRevLett.128.032003).

Conventions:
- 2D square lattice with periodic BCs, axes mu=0 (x), mu=1 (y)
- U_mu(x) is a U(1) link variable on link (x -> x+mu). In the code, U has shape [B, 2, Nx, Ny, 2] and 
so stores links in both directions mu=0,1 for each site x=(x,y).
- Represent complex numbers as (re, im) pairs in float tensors.

Training data is generated from Monte Carlo samples of compact U(1) lattice gauge theory. This produces 
field configurations distributed according to the Wilson action. Thus, the network can be trained to predict local observables such as the local action density from the link configuration.

The loss function is MSE between predicted and true values of the local action density (1 - Re(P)) at each site. Hence, values are in [0,2].


# Example usage:


To train a U(1) the model, it is preferred to use a config yaml file, e.g., config_u1lcnn.yaml in this directory.
python ../main.py --config config_u1lcnn.yaml    
It is also possible to run with command line arguments, e.g.,
python ../main.py --L 16 --beta 0.5 --n_steps 5000 --batch_size 16 --model_outpath runs/u1lcnn/ckpt.pt
    
To test a trained model:
python ../main.py --config config_u1lcnn.yaml --test --model_outpath runs/u1lcnn/ckpt.pt

This will save plots of training loss and predictions vs true values of the action density to the same output directory as the model checkpoint.
