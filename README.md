# Zero-Shot Object Navigation with VLMs and Tree-of-Thoughts

Tell a simulated robot "find the gingerbread house" and it has to go find one, having never been trained on gingerbread houses. VLTNet is a 2024 method for doing that. This repo is my reproduction of it, a run against the baseline it claims to beat, and the reason I stopped trusting the number I had been calling accuracy.

![Egocentric view from one evaluation episode](media/episode.gif)

*Egocentric view from one evaluation episode in AI2-THOR.*

## The result

Two metrics pointing in opposite directions. This is `success_agg.py` on the Pasture longtail split, read straight off the terminal.

The two agents drew different episodes: VLTNet was given GingerbreadHouse, RiceCooker and Tricycle, the baseline Crate, EspressoMachine and Surfboard. So this is not a paired comparison and the gap between the two columns should not be read as one.

| | VLTNet | GLIP baseline |
| --- | --- | --- |
| `action_success` | 0.806 | 0.646 |
| `success`, target actually found | 0.333 | 0.0 |
| SPL | 0.206 | 0.0 |
| `vision_failure_fraction` | 0.667 | 1.0 |
| episodes | 3 | 3 |

Three episodes is an anecdote, not a benchmark. Read every number here that way.

VLTNet found its target once in three tries, the rice cooker, at an SPL of 0.206. The GLIP baseline found its target zero times in three, and scored 0.646 on `action_success`.

That 0.646 is the figure I had been quoting as accuracy, and it is not one. `success_agg.py:133` computes `action_success` as `successful_actions / total_actions`: the fraction of individual movement commands the simulator carried out instead of rejecting. An agent that glides around a room without bumping into anything and never finds the object scores well on it. It measures how cleanly the agent moves. It says nothing about whether the task got done.

Every action-level figure from my write-up is this same field. Across three runs each, VLTNet scored 0.650, 0.685 and 0.886 against the baseline's 0.600, 0.646 and 0.624, so VLTNet does lead consistently. It leads on movement quality. The two aggregations in the table are the only ones I have alongside `success`, and they are the ones that changed my mind about what was being measured.

`success_agg.py` sorts each failed episode into vision, exploration or planning, and every failure here was recorded as a vision failure. The obvious reading is that perception was the bottleneck and routing was fine. I no longer think that reading is safe: vision is the fallback branch, and the conditions for the other two cannot fire under this config. See below.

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

Each step, GLIP is asked what objects and room types are in the current RGB frame. Depth and pose project those detections into a top-down semantic map, and the boundary between explored and unexplored space gives a set of candidate frontiers. `tree_of_thoughts.py` then hands GPT-3.5 the goal phrase and what was detected near each frontier, explores several reasoning paths over them, and returns one index. A fast-marching planner turns that into movement. A ViLT visual-question-answering model checks candidate detections against the goal description, which is what is meant to separate "the brown gingerbread house" from the other three gingerbread houses in the room.

The baseline, `glip_runner.py`, is ESC: the same perception and mapping, but frontiers are scored by probabilistic soft logic over object co-occurrence statistics instead of by an LLM. That is the comparison the table above is measuring.

Both run on AI2-THOR, over RoboTHOR's 1,800 validation episodes and seven Pasture splits of 360 episodes each.

## What is upstream and what is mine

Almost all of the code here is other people's, and the method is other people's too.

| Path | Origin |
| --- | --- |
| `GLIP/` | [GLIP](https://github.com/microsoft/GLIP), Microsoft, CVPR 2022. Keeps its own MIT license. |
| `src/clip/` | [CLIP](https://github.com/openai/CLIP), OpenAI |
| `pasture_runner.py`, `path_visualization.py`, `success_agg.py`, `class_templates/`, `hparams/`, `prompt_templates/`, most of `src/` | [CoW on Pasture](https://github.com/columbia-ai-robotics/cow), Columbia, CVPR 2023 |
| `robothor_challenge.py` | [RoboTHOR challenge harness](https://github.com/allenai/robothor-challenge), AI2, modified downstream |
| `VLTNet_runner.py`, `tree_of_thoughts.py`, `src/models/VLTNet.py` | VLTNet, [arXiv:2410.18570](https://arxiv.org/abs/2410.18570) |
| `glip_runner.py`, `src/models/GLIP_FBE_PSL.py`, `ablations/npys/` | ESC, [arXiv:2301.13166](https://arxiv.org/abs/2301.13166) |
| `utils_fmm/`, `utils_glip.py`, `get_co_occur.py` | Shipped with the method code above |

Mine is the reproduction: getting a 2022-to-2024 research stack to build and run at all, running both agents, and reading the output carefully enough to notice which column answered the question. The environment pin for `tbb` had to move to 2020.3 before conda would solve, the GLIP CUDA extension needed rebuilding from source, and the checkpoint path in the original instructions pointed one directory above where the agents look for it. The gif and the numbers do not exist without that.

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
python success_agg.py --result-dir results/VLTNet_longtail_longtail/

python path_visualization.py --out-dir viz/ \
  --thor-floor FloorPlan_Val3_5 \
  --result-json results/VLTNet_longtail_longtail/FloorPlan_Val3_5_GingerbreadHouse_1.json \
  --thor-build pasture_builds/thor_build_longtail/longtail.x86_64
```

Video assembly shells out to `ffmpeg`.

## Where it stops

Three episodes per agent. Enough to catch a metric behaving strangely, nowhere near enough to rank two methods. The full sweep is thousands of episodes and I did not finish it.

The failure bucketing needs the same suspicion as everything else. `success_agg.py` decides an episode is an exploration or planning failure only when its trajectory is exactly 251 entries long, while `glip_config.yaml` caps episodes at 500 steps. If those two never meet, every failure falls through to the vision bucket by default, which would explain a `vision_failure_fraction` of exactly 1.0. I would reconcile the step cap before leaning on that split.

Aggregating across all my runs at once returned an `action_success` of 0.000851, which cannot be reconciled with the per-run values. Something in that path does not normalise, and I never traced it.

Both agents ran at their published defaults, so this measures the methods as shipped, not a tuned comparison. Everything here is simulation. There is no robot, no real-world transfer, and no claim about either.

## License

MIT for my work. `GLIP/` is Microsoft's and carries its own MIT license; the CoW, ESC and VLTNet components remain under their original terms.
