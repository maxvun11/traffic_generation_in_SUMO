# Traffic Scenario Generation in SUMO with GANs

Can a generative adversarial network learn to produce **valid vehicle routes** for the
[SUMO](https://eclipse.dev/sumo/) traffic simulator, as an alternative to SUMO's random trip generator?
This repository holds the code and recorded results of a Final Year Project (Bachelor of Software
Engineering (Hons), Universiti Tunku Abdul Rahman, May 2025). The project compares a basic **GAN** with a
**Wasserstein GAN with gradient penalty (WGAN-GP)** on two small SUMO road networks: a triangle and a box.

**Headline result:** WGAN-GP was more accurate than the basic GAN on both networks. Its best run reached
**89.89%** on the triangle (GAN: 88.93%) and **87.40%** on the box (GAN: 84.23%). Both models scored
higher on the simpler triangle network than on the box.

---

## 1. Goal

### The problem

- **Random trips aren't realistic.** SUMO's `randomTrips.py` picks origins and destinations at random. The
  trips are statistically plausible but ignore the spatial and behavioural context of real traffic.
- **GAN output doesn't fit SUMO.** A GAN can learn traffic patterns, but its raw output doesn't follow
  SUMO's road network, its connectivity rules or its XML format. In an early test on a real map
  (Bandar Sungai Long, from OpenStreetMap), a WGAN trained on SUMO trip XML for 1,000 epochs produced a
  trip file that SUMO loaded but couldn't simulate, because some coordinates fell outside the map. The GAN
  had no awareness of the network's boundaries.

  <p>
  <img src="docs/img/sumo-randomtrips.png" width="49%" alt="SUMO-GUI running randomTrips.py traffic on the Sungai Long map: vehicles moving through a signalised junction">
  <img src="docs/img/sumo-failed-simulation.png" width="49%" alt="SUMO-GUI log: 'Error: Vehicle 4 has no valid route. No connection between edge 778702111 and edge 149515387#3', simulation quits">
  </p>

  *Left: SUMO running `randomTrips.py` traffic on the Sungai Long network. Right: the GAN-generated trip
  file, which SUMO rejects with "no valid route. No connection between edge … and edge …".*
- **No route-level metrics.** Earlier work judged GAN traffic on aggregate behaviour (flow, congestion,
  travel time). It rarely measured how far each generated route was from a route that actually exists
  in the network.

### Objectives

1. **Build a GAN-based route generation framework** that synthesises routes from noise instead of from
   rule-based random sampling.
2. **Make the generated routes SUMO-compatible** by mapping them onto valid network paths and checking them
   visually, both in SUMO-GUI and on coordinate plots of the network.
3. **Evaluate accuracy** with route-level metrics (accuracy, MAE, RMSE, sMAPE), using a basic GAN as the
   benchmark for WGAN-GP under the same evaluation.

### Scope

The networks are deliberately tiny, so that **every valid route can be listed**. The training data is
then the complete route set, the data has no diversity gaps, and each generated route can be scored
exactly against the nearest real one. Real-world maps, live data and city-scale networks are out of scope.

---

## 2. How it works

The project followed an iterative loop: prepare data, design and train the GAN, run the output in SUMO
(and adapt the model if the simulation fails), then evaluate and tune until the results are satisfactory.

<img src="docs/img/workflow.png" alt="Flowchart: identify objectives, search GAN models, amend for SUMO compatibility, prepare datasets, design GAN, train, run simulation; if unsuccessful amend the model, otherwise monitor, evaluate and benchmark, and repeat design until satisfied, then record results">

### 2.1 Networks

Both networks were drawn in SUMO NetEdit as bidirectional rings.

<p>
<img src="docs/img/netedit-triangle.png" width="49%" alt="SUMO NetEdit showing the triangle network: 3 nodes, 6 edges">
<img src="docs/img/netedit-box.png" width="49%" alt="SUMO NetEdit showing the box network: 4 nodes, 8 edges">
</p>

| Network | Nodes (x, y) | Valid routes |
|---|---|---|
| Triangle | J0 (0, 0), J1 (300, 300), J2 (600, 0) | 6 |
| Box | J0 (0, 0), J1 (200, 0), J2 (200, −200), J3 (0, −200) | 8 |

Each network is defined by SUMO's three plain-XML files. For the box:

```xml
<!-- .nod.xml: junctions -->
<node id="J0" x="0.00"   y="0.00"    type="priority"/>
<node id="J1" x="200.00" y="0.00"    type="priority"/>
<node id="J2" x="200.00" y="-200.00" type="priority"/>
<node id="J3" x="0.00"   y="-200.00" type="priority"/>

<!-- .edg.xml: E* runs clockwise, -E* anticlockwise -->
<edge id="E0"  from="J0" to="J1"/>  <edge id="-E0" from="J1" to="J0"/>
<edge id="E1"  from="J1" to="J2"/>  <edge id="-E1" from="J2" to="J1"/>
<edge id="E2"  from="J2" to="J3"/>  <edge id="-E2" from="J3" to="J2"/>
<edge id="E3"  from="J3" to="J0"/>  <edge id="-E3" from="J0" to="J3"/>

<!-- .con.xml: allowed turns, so vehicles stay on the ring in one direction -->
<connection from="E0" to="E1"/>   <connection from="-E0" to="-E3"/>
<connection from="E1" to="E2"/>   <connection from="-E1" to="-E0"/>
<connection from="E2" to="E3"/>   <connection from="-E2" to="-E1"/>
<connection from="E3" to="E0"/>   <connection from="-E3" to="-E2"/>
```

### 2.2 Route encoding and training data

A route is the sequence of node indices visited around the ring. The connection file allows every start
node in both directions, so the complete set of valid routes is:

```
Box (8):      [0,1,2,3] [1,2,3,0] [2,3,0,1] [3,0,1,2]     clockwise
              [0,3,2,1] [3,2,1,0] [2,1,0,3] [1,0,3,2]     anticlockwise
Triangle (6): [0,1,2] [1,2,0] [2,0,1] [0,2,1] [1,0,2] [2,1,0]
```

`permutations_for_cycle(n)` in [wgan_route_generator.py](wgan_route_generator.py) builds this set. It is
the "real" data both models learn from.

### 2.3 Models

Both generators are three-layer MLPs that map a 5-dimensional noise vector to `n` real numbers, one per
route position.

| | Basic GAN | WGAN-GP |
|---|---|---|
| Judge | Discriminator with a sigmoid output (real/fake probability) | Critic with an unbounded score (estimates Wasserstein distance) |
| Loss | Binary cross-entropy | Wasserstein loss + gradient penalty |
| Stabilisers | Soft labels (0.9 / 0.1), small Gaussian noise added to real samples | Gradient penalty λ = 10, 5 critic updates per generator update |
| Hidden size / batch size | 128 / 4 | 128 / 4 |
| Learning rate | 2e-4 | 5e-5 (Adam, β = 0.5, 0.9) |
| Epochs (report) | Triangle 300, Box 9,000 | Triangle 10,000, Box 9,000 |

WGAN-GP was chosen because the basic GAN's Jensen–Shannon objective is prone to vanishing gradients and
mode collapse. The critic gives the generator a smooth, informative signal even when the generated routes
are still poor.

### 2.4 Evaluation

The generator outputs real-valued routes such as `[2.0192, 2.9557, -0.0317, 1.1390]`. Each one is
**snapped** to the valid route with the lowest mean absolute error (here `[2, 3, 0, 1]`). The snapped
route is executable in SUMO, and the distance between the two routes measures quality. With $g_i$ as the
generated values, $s_i$ as the snapped values and $L$ as the route length:

$$\text{Accuracy} = \Bigl(1 - \frac{\sum_i |g_i - s_i|}{\sum_i |s_i|}\Bigr) \cdot 100\%$$

$$\text{MAE} = \frac{1}{L}\sum_i |g_i - s_i| \qquad
\text{RMSE} = \sqrt{\frac{1}{L}\sum_i (g_i - s_i)^2} \qquad
\text{sMAPE} = \frac{100\%}{L}\sum_i \frac{2\,|g_i - s_i|}{|g_i| + |s_i| + \epsilon}$$

Each run generates 8 routes, and a run's score is the mean over those routes. RMSE well above MAE points
to a few large outliers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/snapping-dark.png">
  <img src="docs/img/snapping-light.png" width="480" alt="Box network with one generated route [2.02, 2.96, -0.03, 1.14] drawn in blue close to the corners J2, J3, J0, J1, which are circled as the snapped route [2, 3, 0, 1]; accuracy 96.1%">
</picture>

### 2.5 Visualisation

Generated values are drawn on the real network geometry. The integer part of a value selects the edge and
the fractional part $d$ is the position along it:

$$(x, y) = \bigl(x_{start} + (x_{end} - x_{start})\,d,\; y_{start} + (y_{end} - y_{start})\,d\bigr)$$

A perfect generator would trace the triangle or box exactly. The best WGAN runs come close: most points
sit near the corners, and the lines that cut across the middle are the routes that lost accuracy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/best-routes-dark.png">
  <img src="docs/img/best-routes-light.png" alt="The 8 routes of Triangle WGAN run 3 (89.89%) and Box WGAN run 3 (87.40%) drawn over the real networks; most points cluster at the corners, a few lines cut across the interior">
</picture>

---

## 3. Walkthrough

### Setup

```powershell
python -m pip install -r requirements.txt   # matplotlib, numpy, torch
python test_routes.py                       # self-checks, ~10 s
```

`test_routes.py` checks that the recorded runs reproduce every accuracy, MAE, RMSE and sMAPE value
published in the report.

### Step 1: reproduce the report's results

```powershell
python evaluate_routes.py --compare
```

This prints the metrics table from section 4 and draws the Triangle-vs-Box accuracy charts for both models.
The 12 runs (3 runs × 2 models × 2 networks, 8 routes each) are stored in
[recorded_routes.json](recorded_routes.json). The original Colab training runs can't be replayed
bit-for-bit, so their outputs are kept as data.

### Step 2: inspect one run route by route

```powershell
python evaluate_routes.py --nodes 4 --model WGAN            # best run
python evaluate_routes.py --nodes 3 --model GAN --run 2     # a specific run
```

This prints each route next to its snapped valid route with all four metrics and an sMAPE rating
(Excellent < 20%, Good < 50%, Moderate < 100%). It then plots the routes that lie within ±0.3 of real nodes
on the network (`--max-deviation` changes the threshold).

### Step 3: train the baselines yourself

```powershell
python baseline_gan.py --model wgan --nodes 4    # 10,000 epochs by default
python baseline_gan.py --model gan  --nodes 3    # 9,500 epochs by default
python baseline_gan.py --model wgan --nodes 3 --epochs 500   # quick try
```

These scripts are the GAN and WGAN-GP configurations from the project notebooks. They train on the valid
route set, sample 8 routes and print the same evaluation report. Results vary with hardware and seed.

### Step 4: the constrained generator (follow-up)

```powershell
python wgan_route_generator.py --nodes 4 --epochs 2000 --num-samples 8
python wgan_route_generator.py --nodes 3 --checkpoint wgan_route_checkpoint.pt
```

This is a follow-up to the report. Instead of emitting real numbers that need snapping, the generator
outputs an n×n matrix that a Sinkhorn step turns into an approximately doubly stochastic matrix, close to a
permutation. Gumbel noise keeps the samples varied, and a reconstruction loss keeps them close to real
routes. At sampling time each matrix is assigned to the valid route it scores highest on, so **every output
is a valid SUMO route by construction**. That addresses the report's main limitation directly.

---

## 4. Results

Mean metrics over the 8 routes of each run, as published in Chapter 6 of the report (reproduced by
`evaluate_routes.py --compare`):

| Network | Run | Accuracy | MAE | RMSE | sMAPE |
|---|---|---:|---:|---:|---:|
| Triangle | GAN 1 | 81.67% | 0.1833 | 0.1985 | 77.32% |
| Triangle | GAN 2 | 83.91% | 0.1609 | 0.1776 | 75.76% |
| Triangle | GAN 3 | 88.93% | 0.1107 | 0.1249 | 71.77% |
| Triangle | WGAN 1 | 82.27% | 0.1773 | 0.2044 | 77.52% |
| Triangle | WGAN 2 | 84.75% | 0.1525 | 0.1823 | 74.50% |
| Triangle | WGAN 3 | **89.89%** | **0.1011** | **0.1150** | 71.86% |
| Box | GAN 1 | 80.87% | 0.2869 | 0.3317 | 63.15% |
| Box | GAN 2 | 81.38% | 0.2794 | 0.3296 | 60.10% |
| Box | GAN 3 | 84.23% | 0.2365 | 0.2907 | 63.76% |
| Box | WGAN 1 | 80.91% | 0.2864 | 0.3208 | 64.82% |
| Box | WGAN 2 | 83.22% | 0.2518 | 0.2835 | 59.56% |
| Box | WGAN 3 | **87.40%** | **0.1890** | **0.2073** | **58.33%** |

| Mean of 3 runs | GAN accuracy | WGAN accuracy |
|---|---:|---:|
| Triangle | 84.84% | **85.64%** |
| Box | 82.16% | **83.84%** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/metrics-dark.png">
  <img src="docs/img/metrics-light.png" alt="Dot plot of accuracy, MAE, RMSE and sMAPE for Triangle and Box, GAN versus WGAN, with each run and the 3-run mean. WGAN's mean is better on accuracy and MAE for both networks; Triangle beats Box on accuracy, MAE and RMSE, but Box has lower sMAPE">
</picture>

**Training behaviour.** The losses below are plotted from the logs in the report's appendix, taken every
50 epochs (triangle GAN), 2,000 epochs (triangle WGAN) or 500 epochs (box):

- **WGAN critic loss:** in every WGAN run it fell from about 8 to below 0 by the first logged checkpoint,
  then stayed between about −2.4 and 0.
- **Box WGAN 1:** the generator loss stayed flat around 0.5 for the whole run, the steadiest curve in the
  study.
- **Box GAN:** the generator loss was the most volatile, with swings of more than 3 between consecutive
  checkpoints in run 3. That's typical of basic-GAN instability.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/losses-dark.png">
  <img src="docs/img/losses-light.png" alt="Eight small line charts: generator loss (top) and discriminator or critic loss (bottom) over epochs for Triangle GAN, Triangle WGAN, Box GAN and Box WGAN, three runs each">
</picture>

---

## 5. Conclusion

1. **WGAN-GP beats the basic GAN on accuracy.** It was ahead on both networks, in both its best run and its
   3-run mean. Accuracy and MAE favour WGAN in every run pairing. RMSE favours WGAN on the box, but on the
   triangle the GAN's runs 1 and 2 had slightly lower RMSE.
2. **Topology complexity matters.** On accuracy, MAE and RMSE, both models did better on the 3-node
   triangle than on the 4-node box. More nodes means more valid permutations to cover, so training gets
   harder. This is the scalability cost to expect on real maps.
3. **Read sMAPE with care.** It is the one metric where the box scores better than the triangle. Node index
   `0` causes this: wherever the snapped value is 0, any non-zero generated value scores close to the
   200% maximum. The triangle has a 0 in one of its 3 positions and the box in one of its 4, so the
   triangle is penalised more. Accuracy, MAE and RMSE are the more reliable metrics for this encoding.

   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="docs/img/smape-zero-dark.png">
     <img src="docs/img/smape-zero-light.png" alt="Bar chart: positions snapped to node 0 contribute 200% sMAPE on both networks, other positions 12% (triangle) and 16% (box)">
   </picture>
4. **Snapping makes the outputs usable in SUMO.** After snapping, every generated route is one of the valid
   network routes and can run in SUMO. Plots of the best routes trace the triangle and box clearly. This
   supports the core idea that a GAN can replace random trip generation with learned, network-aware routes.

### Limitations

- **Toy networks:** they have a closed route set (6 or 8 routes). The approach hasn't been tested on a real
  city network.
- **Small samples:** each run is scored on 8 generated routes, and each configuration was trained only
  3 times.
- **Unequal training budgets:** the triangle GAN trained for 300 epochs and the triangle WGAN for 10,000.
- **Snapping hides errors:** a raw output can be far from every valid route and still snap to one. The
  constrained generator (step 4) removes the need for snapping.
- **SUMO files not included:** the SUMO network files and the XML route-conversion step used for the
  SUMO-GUI checks aren't in this repository.

### Future work (from the report)

- **Real networks:** scale to OpenStreetMap or GIS road networks, such as the Bandar Sungai Long map that
  motivated the project.
- **Faster training:** use multi-GPU or PyTorch DDP.
- **Other generative models:** compare WGAN-GP with VAEs and with Transformer- or StyleGAN-based
  generators.

---

## Repository layout

| File | Purpose |
|---|---|
| [evaluate_routes.py](evaluate_routes.py) | Snapping, accuracy / MAE / RMSE / sMAPE, report printout, network plots, comparison charts |
| [recorded_routes.json](recorded_routes.json) | The 12 generated runs analysed in the report, `{nodes: {model: [run1, run2, run3]}}` |
| [baseline_gan.py](baseline_gan.py) | Unconstrained GAN and WGAN-GP baselines (real-valued output, scored after snapping) |
| [wgan_route_generator.py](wgan_route_generator.py) | Constrained Sinkhorn WGAN-GP, valid routes by construction (follow-up work) |
| [test_routes.py](test_routes.py) | Self-checks, including reproduction of the report's numbers |
| [docs/make_figures.py](docs/make_figures.py) | Regenerates the README charts in `docs/img/` (light and dark) |
| [docs/training_logs.json](docs/training_logs.json) | Loss logs from the report's appendix (Tables 7.1–7.4) |

**Tools used in the project:** Python, PyTorch, NumPy, Matplotlib, SUMO / SUMO-GUI / NetEdit, JOSM
(OpenStreetMap editing), Anaconda, VS Code.
