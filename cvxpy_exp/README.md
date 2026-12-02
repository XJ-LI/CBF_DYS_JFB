# cvxpy_exp

Trains a neural-network policy with a CBF safety filter using CVXPYLayers. 

## Install

```bash
pip install torch cvxpy cvxpylayers diffcp numpy pandas matplotlib tqdm psutil
```

## Run

Examples: 

```bash
python examples/train_single_integrator.py         # 50-agent 3D single integrator swarm
python examples/train_double_integrator_single.py  # 1 agent, 2D double integrator
python examples/train_double_integrator.py         # 6 agent, 2D double integrator
python examples/train_quadrotor_multi.py           # 5  quadrotors
python examples/train_quadrotor_swarm.py           # 30 quadrotor swarm
python examples/train_quadrotor_100.py             # 30 quadrotor swarm
```


