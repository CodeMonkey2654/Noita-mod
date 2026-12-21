# 07. Control Frequency, Chunking, and Lockstep

## Choosing How Often the Agent Decides

Noita runs at **60 FPS**, or 16.67 ms per frame. Letting the policy decide on every frame creates three problems.

First, the horizon explodes. A three-minute descent through the Mines becomes 10,800 steps, which makes PPO credit assignment and generalized advantage estimation noisy, because reward must be propagated back across many more decisions.

Second, communication overhead grows. Sixty exchanges between Lua and Python per second spend CPU time on file synchronization instead of simulating physics.

Third, real-time execution is fragile to latency. In a non-lockstep mode where the game keeps advancing while Python runs inference or a PPO update, actions arrive late. RoPlay (Durst et al., 2026) measured exactly this failure at 60 FPS: executing predictions on arrival under 100 ms of latency collapsed the win rate from **48% to 12% or lower**.

Holding one action for too long is also harmful. An action repeat of 12 frames (200 ms) makes reactive bullet-dodging and precise levitation sluggish, which is fatal in permadeath combat.

## Four Frames per Decision, in Strict Lockstep

Training uses **`K = 4` frames per decision**, which is **15 Hz**, or 66.7 ms per step, in strict lockstep through `FileChannel`. Observations and actions are exchanged through `noita_rl_obs.bin` and `noita_rl_act.txt`, stored on `/dev/shm` tmpfs on Rosie and Docker, or on a local SSD on Windows with unrestricted Lua.

Lockstep means that neither side advances without the other. The mod blocks in `OnWorldPreUpdate` until Python writes a command whose `seq` equals the expected sequence number. It holds that command on every one of the 4 frames, applying rising-edge press semantics on the first frame, and emits the NRCH observation packet in `OnWorldPostUpdate` of the fourth frame.

This removes frame drift during PPO updates. When the learner pauses for 200 ms to run backpropagation, every Noita instance simply waits, and no agent dies to an off-screen enemy while the optimizer runs. Because the game advances by exactly four frames per decision regardless of how long computation takes, every transition corresponds to the same simulated duration. That keeps the environment a well-defined Markov decision process with a fixed time step, which is what the discount factor and advantage estimation assume. Without lockstep, the number of elapsed frames per decision would vary with machine load, and identical actions could produce different outcomes.

The value `K = 4` is fixed for each run. A constant `dt = 66.7 ms` keeps the discount `γ = 0.995` (half-life about 9.2 s) exact during 15 Hz combat, without the discount corrections that variable-duration semi-MDP steps would require.

Screen-strip polling through `PrintWindowCapture` is not used for training. The RGB telemetry strip is kept only for sandboxed, human-facing demos. All RL training, on the Windows 4090 machine and on Rosie, uses strict lockstep `FileChannel`.

## Real-Time Non-Lockstep Play

If the agent is ever run live against an unmodified 60 FPS window that cannot be paused, lockstep is not available. In that case the appropriate design is RoPlay's pipelined action-chunking protocol: predict a chunk of 4–6 sub-actions at 10–15 Hz while the current chunk is executing, and schedule each sub-action by client frame timestamp. This preserves the 48% win rate, compared with 12% or lower for naive execution, under 100 ms of latency.

## Lockstep Timing and Sequence Contract

```
Frame t+0 (PreUpdate):  Mod waits for noita_rl_act.txt with seq == S.
                        Applies cmd[S] (rising-edge mButtonFrame* set on frame 0).
Frame t+1..t+3:         Mod re-applies held buttons of cmd[S] every frame.
Frame t+3 (PostUpdate): Mod runs A.sense() (budget ≤ 2.5 ms), writes the 19,454-byte
                        NRCH frame. The CRC32 sits at bytes 12–16 and covers every other byte.
                        The file is written to noita_rl_obs.bin.tmp and renamed into place.
Python (FileChannel):   Reads seq == S, accepts the frame only when frame_delta equals
                        the command's repeat (4 in combat, 0 in the workshop), then writes seq == S+1.
```

The sequence number lets each side confirm that it is responding to the right message, and the CRC32 detects a torn or corrupted packet. The atomic rename ensures that the reader never sees a partially written file. A combat answer whose `frame_delta` is not 4, or a workshop answer whose `frame_delta` is not 0, is a desync, as is an echo that does not match the command.

## Key Numbers

- **Decision rate:** 15 Hz (`K = 4` frames at 60 FPS). This matches human reactive action rates of about 15 decisions per second; 225 steps make a 15-second room, and 2,700 steps make a 3-minute Mines run.
- **Discount factor:** combat steps use `γ = 0.995`, a look-ahead of about `1 / (1 - 0.995) = 200` steps, roughly 13.3 s at 15 Hz. Workshop steps use `γ = 0.99`.
- **Timeout and desync safety:** if Python is quiet for `500 ms` while the mod is waiting for the next command, the mod releases every control, rewrites the frame with the desync outcome, and Python drops that row from the loss. The Python side will wait up to `step_timeout_s` (30 s by default) for a frame to appear. There is no separate pause flag: an update that holds the next command longer than 500 ms is a desync.
- **IPC path on Rosie:** each environment's `channel_dir` lives on `/dev/shm/noita_rl_env_{i}`, a RAM-backed tmpfs, rather than on network or Lustre disk. This cuts file exchange latency from about 2–5 ms to **under 0.05 ms**.

## Alternatives Considered

| Alternative | Advantages | Why It Was Not Chosen |
|---|---|---|
| **60 Hz (`K = 1`) lockstep** | Frame-perfect micro-control. | 4× longer horizons, 4× IPC and sensing overhead, and 4× slower wall-clock time per game second; unnecessary for Mines and combat. |
| **Non-lockstep `PrintWindowCapture` training** | Works without unrestricted Lua. | The game runs ahead during PPO updates, which forces rooms to be reset every rollout; variable elapsed frames break the MDP contract; RoPlay shows that latency collapses reactive play. |
| **Variable `action_repeat ∈ {1, 2, 4, 8}` head** | Faster traversal of empty hallways. | Complicates GAE (`γ^k`), adds an extra action head to explore, and increases the miss rate on sudden projectiles. Better handled later by hierarchical options (Chapter 08). |
| **TCP/WebSocket IPC (`pollnet.dll`)** | Cross-machine streaming. | Requires bundling native DLLs across Windows and Linux Wine/Singularity containers. `FileChannel` on `/dev/shm` works cleanly with no external DLL dependencies. |

## Questions and Answers

**Does `FileChannel` on disk bottleneck 64 parallel environments on Rosie?** On shared Lustre or NFS storage, yes: 64 environments writing 15 files per second produce 960 metadata operations per second and will thrash Lustre. For this reason, placing `channel_dir` on node-local **`/dev/shm`** (RAM tmpfs) is mandatory in `linux/rosie/train.sbatch`.

**Can the agent still use rapid-fire chainsaw wands at `K = 4`?** Yes. Holding `mButtonDownFire = true` across all 4 frames lets Noita's engine fire on every frame, up to 60 shots per second for one-frame wands, while the policy decides aim and movement at 15 Hz.

## Verification

- **Invariant test:** assert `packet.frame - prev_packet.frame == 4` on 100% of non-reset steps across 100,000 steps (`env/desync_per_1k == 0.0`).
- **Throughput test:** measure steps per second on Rosie with `channel_dir=/dev/shm/...` versus `$WORKDIR` at `num_envs = 16` and `32`.

## References

- **RoPlay (Durst et al., 2026, arXiv:2612.29176):** Showed that under 100 ms end-to-end latency at 60 FPS, naive real-time execution collapses the win rate from 48% to 12% or lower, while pipelined 10 Hz chunking of six 60 Hz sub-actions scheduled by timestamp preserves baseline performance.
- **AutoPILOT (Zhao et al., 2026, arXiv:2611.28202):** Highlighted why real-time environments degrade when decision latency is uncoupled from simulation ticks.
