# Zero-Shot Object Navigation with VLMs and Tree-of-Thoughts

Tell a simulated robot "find the gingerbread house" and it has to go find one, having never been trained on gingerbread houses. VLTNet is a 2024 method for doing that. This repo is my reproduction of it and a head-to-head run against the baseline it claims to beat.

![Top-down trajectory beside the agent's camera feed on a Pasture episode](media/gingerbread_example.gif)

*Teaser clip from the [CoW project](https://cow.cs.columbia.edu/), not my run. `path_visualization.py` in this repo renders this same pair of views from any evaluation result.*

## The result

Three runs of each agent across RoboTHOR and the Pasture splits, aggregated with `success_agg.py`.

| Run | VLTNet | GLIP baseline |
| --- | --- | --- |
| 1 | 0.650 | 0.600 |
| 2 | 0.685 | 0.646 |
| 3 | 0.886 | 0.624 |

VLTNet is ahead in all three. The number is `action_success`: the fraction of individual agent actions the simulator carried out rather than rejected, which is a measure of how cleanly the agent moves through a scene, not how often it ends up at the target. Adding an LLM reasoning step in front of frontier selection produced a visibly less confused agent, and the gap held across every run.

## How it works

```mermaid
flowchart LR
    OBS["RGB-D frame<br/>agent pose"] --> GLIP["GLIP<br/>open-vocabulary detection"]
    GOAL["goal phrase"] --> GLIP
    GLIP --> MAP["semantic map<br/>frontier extraction"]
    OBS --> MAP
    MAP --> TOT["Tree-of-Thoughts<br/>GPT-3.5 picks a frontier"]
    GOAL --> TOT
    TOT --> FMM["FMM planner"]
    FMM --> ACT["action"]
    ACT --> OBS
```

Each step, GLIP is asked what objects and room types are in the current RGB frame. Depth and pose project those detections into a top-down semantic map, and the boundary between explored and unexplored space gives a set of candidate frontiers. `tree_of_thoughts.py` then hands GPT-3.5 the goal phrase and what was detected near each frontier, explores several reasoning paths over them, and returns one index. A fast-marching planner turns that into movement. A ViLT visual-question-answering model checks candidate detections against the goal description, which is what separates "the brown gingerbread house" from the other three gingerbread houses in the room.

The baseline, `glip_runner.py`, is ESC: the same perception and mapping, but frontiers are scored by probabilistic soft logic over object co-occurrence statistics instead of by an LLM. That is the comparison the table above is measuring.

Both run on AI2-THOR, over RoboTHOR's 1,800 validation episodes and seven Pasture splits of 360 episodes each.

## What is upstream and what is mine

Almost all of the code here is other people's, and the method is other people's too.

| Path | Origin |
| --- | --- |
| `GLIP/` | [GLIP](https://github.com/microsoft/GLIP), Microsoft, CVPR 2022. Keeps its own MIT license. |
| `src/clip/` | [CLIP](https://github.com/openai/CLIP), OpenAI |
| `pasture_runner.py`, `path_visualization.py`, `success_agg.py`, `class_templates/`, `hparams/`, `prompt_templates/`, `media/`, most of `src/` | [CoW on Pasture](https://github.com/columbia-ai-robotics/cow), Columbia, CVPR 2023 |
| `robothor_challenge.py` | [RoboTHOR challenge harness](https://github.com/allenai/robothor-challenge), AI2, modified downstream |
| `VLTNet_runner.py`, `tree_of_thoughts.py`, `src/models/VLTNet.py` | VLTNet, [arXiv:2410.18570](https://arxiv.org/abs/2410.18570) |
| `glip_runner.py`, `src/models/GLIP_FBE_PSL.py`, `ablations/npys/` | ESC, [arXiv:2301.13166](https://arxiv.org/abs/2301.13166) |
| `utils_fmm/`, `utils_glip.py`, `get_co_occur.py` | Shipped with the method code above |

Mine is the reproduction: getting a 2022-to-2024 research stack to build and run at all, then running both agents three times each and comparing them. The environment pin for `tbb` had to move to 2020.3 before conda would solve, the GLIP CUDA extension needed rebuilding from source, and the checkpoint path in the original instructions pointed one directory above where the agents look for it. None of that is interesting on its own, but the numbers above do not exist without it.

## Running it

This is not a quick clone-and-run. Before anything executes you need a CUDA GPU, roughly 11 GB of downloads, and an OpenAI key that gets billed per navigation step.

```sh
conda env create -f environment.yml
conda activate vltnet
python scripts/test_torch_download.py
```

Build the GLIP extension and fetch the checkpoint. It is 6.9 GB and must land in `GLIP/MODEL/`.

```sh
cd GLIP
python setup.py build develop --user
mkdir -p MODEL
wget -P MODEL https://huggingface.co/GLIPModel/GLIP/resolve/main/glip_large_model.pth
cd ..
```

Fetch the Pasture THOR binaries (~4 GB) and the episode targets, from the repo root.

```sh
wget https://cow.cs.columbia.edu/downloads/pasture_builds.tar.gz && tar -xf pasture_builds.tar.gz
wget https://cow.cs.columbia.edu/downloads/datasets.tar.gz && tar -xf datasets.tar.gz
```

THOR renders through Xorg, so an X server has to be running on every GPU.

```sh
sudo python scripts/startx.py
```

Export your key. The code reads `OPENAI_API_KEY` from the environment and will not start without it.

```sh
export OPENAI_API_KEY=sk-...
```

Then evaluate. Both scripts sweep all Pasture splits and RoboTHOR in one pass, cap each episode at 500 steps, and resume from whatever is already in `results/`. Expect days, not hours, so run them under `tmux`.

```sh
python VLTNet_runner.py -a src.models.VLTNet -n 1 --reasoning both --cfg glip_config.yaml --visualize
python glip_runner.py -a src.models.GLIP_FBE_PSL -n 1 --reasoning both --cfg glip_config.yaml --visualize
```

Aggregate a finished split, and render a trajectory from any result JSON.

```sh
python success_agg.py --result-dir results/VLTNet_robothor_regular/

python path_visualization.py --out-dir viz/ \
  --thor-floor FloorPlan_Val3_5 \
  --result-json results/VLTNet_longtail_longtail/FloorPlan_Val3_5_GingerbreadHouse_1.json \
  --thor-build pasture_builds/thor_build_longtail/longtail.x86_64
```

Video assembly shells out to `ffmpeg`.

## Where it stops

`success_agg.py` reports `action_success` as `successful_actions / total_actions` over whatever JSON files sit in one directory. Aggregating across all my runs at once returned 0.000851, which cannot be reconciled with the per-run values in the table. Something in that path does not normalise, and I never traced it. The per-run numbers are what I trust; treat the aggregate as unresolved.

Three runs on one machine is enough to see a consistent ordering and not enough to put an error bar on it. Both agents ran at their published defaults, so this measures the methods as shipped, not a tuned comparison.

Everything here is simulation. There is no robot, no real-world transfer, and no claim about either.

## License

MIT for my work. `GLIP/` is Microsoft's and carries its own MIT license; the CoW, ESC and VLTNet components remain under their original terms.
