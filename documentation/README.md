# Documentation

Three readings of the same system.

The [paper companion](paper/methods-and-system-overview.md) is the narrative. It walks from Noita's partial observability through sensing, the actor-critic, the action split, lockstep, and the curriculum, in prose that can move into a methods section.

The [research chapters](research/README.md) are the design argument: why the grids are asymmetric, why entities are a set, why combat and the Holy Mountain do not share a discount, and why depth alone is a bad score. The citations live there.

The [architecture chapters](architecture/README.md) are the code: constructors, the 19,454-byte frame, settings, and the tests that lock those contracts. Evaluation records and the path from a laptop to Rosie have their own chapters, [evaluation and MLflow](architecture/05-evaluation-and-mlflow-tracking.md) and [local to HPC](architecture/07-local-to-hpc-execution-boundary.md). The cluster steps are in [linux/rosie/README.md](../linux/rosie/README.md).

The repository root [README](../README.md) is the short way in, including the `uv`, `ruff`, `ty`, and `pytest` commands.
