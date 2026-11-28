This repository compares synthetic route generation for triangle and square networks.

## WGAN-GP route generator

Install PyTorch and NumPy:

```powershell
python -m pip install torch numpy
```

Generate 4-node square routes:

```powershell
python wgan_route_generator.py --nodes 4 --epochs 2000 --num-samples 8
```

Generate 3-node triangle routes:

```powershell
python wgan_route_generator.py --nodes 3 --epochs 2000 --num-samples 8
```

The implementation uses WGAN-GP and constrains generated routes to valid permutations of all network nodes. Add `--checkpoint wgan_route_checkpoint.pt` to save a trained checkpoint.
