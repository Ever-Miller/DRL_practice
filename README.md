# Deep Q-learning on Pong and CartPole

A PyTorch implementation of deep Q-learning (DQN). One agent learns Pong from
the screen pixels, and a smaller one learns CartPole.

![A trained agent (right, green) playing Pong](pong.gif)

## Results

Each trained agent played 100 games that were not used for training or for
choosing the checkpoint, always taking the action it rated best.

| Agent | Training | Mean score | Worst | Best | Won |
|---|---|---|---|---|---|
| Pong, `pong_dqn.pt` | 1 million decisions | +7.4 | -8 | +17 | 92% |
| Pong, `ALE_Pong-v5-best_20.dat` | first version, 2025 | +10.4 | -7 | +18 | 96% |
| Pong, random play (20 games) | none | -20.2 | -21 | -19 | 0% |

| CartPole (maximum 500) | Mean score | Worst | Best |
|---|---|---|---|
| seed 0 | 500 | 500 | 500 |
| seed 1 | 500 | 500 | 500 |
| seed 2 | 482 | 249 | 500 |

A Pong game runs until one side has 21 points. The score is the agent's points
minus the opponent's, so it goes from -21 to +21. The games use the default
`ALE/Pong-v5` setting where the emulator repeats the previous action 25% of the
time ("sticky actions"), which makes exact control harder.

![Score during Pong training](pong_training.png)

`pong_dqn.pt` was still improving when training stopped. `kaggle_pong.ipynb`
trains for up to 4 million decisions on a free Kaggle GPU.

The `20` in the name of the 2025 file is not its average score. That version
named the file after the few games that finished in a short window.

## How it works

The network estimates a Q-value for every action: the total future reward
expected after taking it, with later rewards counting slightly less. The agent
plays by picking the action with the highest Q-value. The network is trained so
that

$$Q(s, a) \approx r + \gamma \max_{a'} Q_{\text{target}}(s', a')$$

where $s$ is the state, $a$ the action, $r$ the reward, $s'$ the next state and
$\gamma = 0.99$ the discount.

The settings below are the ones used for Pong.

- **Replay buffer:** training batches are drawn at random from the last 100,000
  moves, because consecutive frames are too alike to learn from in order.
- **Target network:** $Q_{\text{target}}$ is a copy of the network refreshed every
  1,000 updates, so the training target does not shift at every step.
- **Epsilon-greedy exploration:** moves start out random, and the random share
  falls to 1% over the first 200,000 decisions.
- **Preprocessing:** frames become 84x84 grey images. The agent acts every 4
  frames and sees the last 4 images, which shows it which way the ball moves.
- **Parallel games:** 8 games run at once to collect moves faster.
- **Double DQN:** optional, with `--double`. Not used for the results above.

## Run it

```
pip install -r requirements.txt

python cartpole.py                     # train and test CartPole (minutes, CPU)
python test_pong.py --render --games 1 # watch the trained Pong agent
python test_pong.py --games 100        # measure its score
python pong.py                         # train Pong (use a GPU)
python plot_training.py                # redraw the training plot
```

To test the 2025 agent, add `--model ALE_Pong-v5-best_20.dat`.

| File | Contents |
|---|---|
| `dqn.py` | replay buffer, loss, exploration |
| `dqn_model.py` | the two networks |
| `wrappers.py` | Atari preprocessing |
| `pong.py`, `cartpole.py` | training |
| `test_pong.py` | testing, watching, saving a GIF |

## Changes from the first version

- Actions are chosen every 4 frames. Before, frames were skipped twice, so the
  agent acted once every 16.
- Each parallel game explores separately. Before, all 8 shared one random move.
- The step that restarts a finished game is no longer used for training.
- The best checkpoint is chosen by 10 separate evaluation games.
- The saved 2025 weights load again. The code had been changed to a larger
  network that did not match them.
- Training stops at a step limit or a target score.

## Limits

- Each Pong agent comes from a single training run, so a gap of a few points
  between them says little about which code is better.
- The two Pong agents differ in frame skipping and training length.

## Credits

The original code follows *Deep Reinforcement Learning Hands-On* by Maxim Lapan.
The method is from Mnih et al., "Human-level control through deep reinforcement
learning" (Nature, 2015). The 2026 fixes, CartPole script and documentation were
made with help from Claude.
