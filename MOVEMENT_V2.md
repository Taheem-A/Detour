# Movement v2

## J0 — specification and compatibility

A turn consists of one wall placement or one pawn movement. For an open cardinal edge, an empty neighbour is the destination. If the neighbour is the opponent, an open in-board square directly beyond is the destination. When the second edge is blocked or beyond the boundary, either in-board open perpendicular neighbour of the opponent is a legal diagonal landing. Each movement leaves the opponent and inventories unchanged. Goal, ply limit and no-action outcomes retain their existing precedence.

The action schema is version 2: indices 0–3 are U, D, L, R (steps or straight jumps); 4–7 are UL, UR, DL, DR (conditional diagonals); then horizontal and vertical walls in row-major order at offsets 8 and 8 + N(N−1). A(N) = 8 + 2N(N−1). `M:U` resolves using the pre-action state; `M:UL` encodes a diagonal. A displayed landing distinguishes a jump from a step.

Ruleset and schema versions must be present in serialized configuration, replay, neural and benchmark artifacts. Missing versions identify incompatible historical artifacts. Old proofs must remain in their historical database tables and be excluded from v2 queries. Historical checkpoint/replay directories are retained. Legacy gameplay is outside this milestone.

Structural wall connectivity remains ordinary graph BFS ignoring pawn occupancy. Tactical movement distance uses the new transitions with a stationary opponent. No tactical estimate is an exact game-theoretic proof. Any horizon bound must allow a maximum of two rows per move.
