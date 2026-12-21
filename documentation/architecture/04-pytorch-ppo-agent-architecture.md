# The PPO agent

`ActorCritic(observation_space, settings)` is the network. `PPOAgent` is the loop around it. The observation that enters the network is the actor dictionary. The privileged vector arrives beside it, on the `ActRequest`, and is read by the value heads only.

## What the encoder sees

`MultimodalEncoder` runs three branches and projects their concatenation to 256 dimensions.

`GridEncoder` embeds each material class in 8 dimensions and concatenates the 6-column property table. Three stride-2 convolutions of width 32, kernel 3, with SiLU, encode the fine grid. Mean pooling and a linear layer make a 128-dimensional vector. The same tower's feature map, at 32 channels, is kept for the entities. The macro grid paints its class channel the same way, appends the visited bit, and pools to 64 dimensions.

`EntitySetEncoder` builds a token per slot from the 24 entity features, a 16-dimensional type embedding, a 12-column content table, and a bilinear sample of the fine feature map at `entity_grid_pos`. `grid_sample` wants `(x, y)`, so the stored `(row, col)` is swapped, with `align_corners=True`. Masked slots are multiplied by zero and do not attend. An all-pad row would make the softmax undefined, so slot 0 is treated as visible for that row and then multiplied back out. Two pre-norm transformer layers, four heads, hidden size 64, feedforward 128, and dropout 0, implement the set encoder. Masked mean pooling and masked max pooling are concatenated to 128 dimensions.

`LoadoutEncoder` embeds spell ids and a content table, multiplies by a presence bit, and runs a residual 1-D convolution of kernel 3 along the 26 ordered slots of each wand. Charges ride along as a channel, with `-1` meaning an infinite spell. Wand stats are concatenated and the four wands are averaged. Flasks are the four item rows plus a material embedding. Workshop spells, perks, and owned perks have their own projections and are added together; a combat step, whose workshop tensors are zero, still passes through those biases and otherwise adds nothing. The inventory head maps the three groups to 96 dimensions. The player vector plus a biome embedding goes through a two-layer LayerNorm MLP to 96 dimensions.

The five vectors are 128, 64, 128, 96, and 96. Their sum is 512. A linear layer, LayerNorm, and SiLU produce the 256-dimensional input to the GRU.

## Memory and the two policies

`RecurrentMemory` is a one-layer GRU of width 256. `done` is applied before the cell: the incoming hidden state is multiplied by `1 - done`. A new episode therefore cannot read the previous episode's memory, and a rollout chunk that starts mid-episode continues from the hidden state stored with that step. `forward_sequence` is a loop over `forward`, so a step-by-step rollout and a sequence replay are the same function. The tests compare them tensor for tensor.

Weights are orthogonal. Policy-head gains are `0.01`. Value-head gains and each GRU gate are `1.0`. Trunk linears and convolutions use `√2`. Embeddings are normal with standard deviation `0.01`. The GRU update-gate bias, the middle third of each bias vector, is filled with `1.0` so a delayed cue is not forgotten on the first step.

`CombatPolicyHead` is seven linear maps, widths `(3, 3, 24, 3, 2, 5, 5)`. Each map goes through `masked_choice`. Non-finite logits are replaced with 0, and illegal logits, including a huge finite score, are set to negative infinity before the max-shift. The softmax is then taken only over legal scores. If every entry is closed, index 0 is opened. If exactly one entry is open, the returned log-probability and entropy are replaced with zeros that are not connected to the logits, and the gradient of that head on that row is zero. When aim conditioning is on (the default) and the fire head is 0, the aim-bin and aim-radius log-probabilities and entropies are replaced with zeros as well. The sampled aim is kept; it simply receives no credit while the wand is not firing.

`WorkshopPolicyHead` is one linear map of width `workshop_actions` (default 299) and the same masked categorical. The environment's mask is what closes indices. In combat, only `DONE` is open, so that head's contribution is a single legal action and its log-probability and entropy are zero. `ActorCritic` then keeps the combat total or the workshop total according to the mode bit, so the idle head is not even selected into the loss.

The auxiliary readout, off unless `AGENT__AUXILIARY` is set, is a linear map from the GRU state to three numbers: change in the health fraction, mana fraction of the active wand, and the max of the hazard stain channels on the next player vector. It does not read the privileged vector. Its coefficient defaults to `0.1`.

## The critic

There are two `ValueHead`s, one for combat and one for the workshop, selected by the same mode bit. Each embeds the 64-float privileged vector to 64 dimensions, concatenates it with the 256-dimensional hidden state, and maps `320 → 256 → 1` with a SiLU in between. If `privileged_dim` is 0 the embedding is omitted.

Changing the privileged vector changes the value and the value embedding's gradient. It does not change combat logits, workshop logits, sampled actions, or the auxiliary prediction. The unit test locks that, including the gradients of the two policy modules. The value loss itself is not stopped at the GRU output, so the shared encoder and the GRU do receive a gradient that depends on the privileged vector. That is how the extra information improves the representation during training. It does not appear in the forward pass the policy uses at deployment, and `predict` feeds a zero privileged vector because actions do not read it.

## The update

`PPOAgent.learn` resets once, then steps the vector environment until `total_steps`. Every environment-step stores a detached transition: the observation, both actions, the log-probability, the value, the hidden state that entered the step, the `done` flag that entered the step, the reward, the mode, the privileged vector, the masks, and an auxiliary target built from the following observation.

A row is invalid when the outcome is `desync`. The GRU reset for the next step is true on termination, truncation, or an invalid row. A true termination, and a desync, stop the advantage trace and bootstrap from zero. A timeout also stops the trace, so the next episode's return cannot leak backward, but the bootstrap is `timeout_value`: `V` of the timeout observation scored with the hidden state from before the reset. The rollout-end value is computed with a zero `done` flag, so that continuation is not wiped either. Combat steps discount with `gamma_combat`; workshop steps discount with `gamma_workshop`. λ is `gae_lambda`.

Advantages are normalized inside each sequence, on the valid rows only. Fewer than two valid rows, or a near-zero variance, skips the division so the update cannot emit NaN. Each update logs Schulman's approximate KL, `(ratio - 1) - log_ratio`, the fraction of ratios outside the clip range, and explained variance of the returns. Those three keys are `train/approx_kl`, `train/clip_fraction`, and `train/explained_variance`.

Sequences are contiguous chunks of `sequence_length`, default 32, padded at the end. Padding marks `done` and clears `valid`, so the padded steps do not enter the loss and do not carry memory into a later chunk: each chunk reloads the hidden state stored at its first real step.

The loss is the clipped PPO policy term, a clipped value loss, an entropy bonus, and the auxiliary mean squared error. Invalid rows are dropped by a normalized weight. The log-probability ratio is clamped to `exp(±20)` before the clip, which stops a single wild ratio from dominating. Gradients are clipped to `max_grad_norm`, and Adam steps. Metrics averaged over the epochs go to the tracker: policy loss, value loss, entropy, auxiliary loss, total loss, mean episode return when any episode finished, and the desync count.

`predict` is the evaluation path. It carries one hidden state across calls, cleared by `load`, and returns both action heads. Evaluation asks for the mode. The [evaluation chapter](05-evaluation-and-mlflow-tracking.md) describes what is done with those actions.
