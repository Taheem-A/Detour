"""Authoritative headless game engine for Detour with bitboard BFS and Zobrist hashing.

Zero external dependencies (Python standard library only).
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import json
import random
from typing import Any

from detour.engine.actions import ActionCodec, get_action_codec
from detour.engine.types import (
    Action,
    ActionType,
    Direction,
    CARDINAL_DIRECTIONS,
    DIRECTION_BY_DELTA,
    MOVEMENT_RULESET_VERSION,
    ACTION_SCHEMA_VERSION,
    GameConfig,
    Outcome,
    TerminalReason,
)

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    """Deterministic 64-bit mixing function for arbitrary integer keys."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


class BoardGeometry:
    """Precomputed bitboard masks and deterministic Zobrist tables for an N x N board."""

    def __init__(self, board_size: int) -> None:
        n = board_size
        self.n = n
        self.num_cells = n * n
        self.num_h_walls = (n - 1) * n
        self.num_v_walls = n * (n - 1)
        self.codec: ActionCodec = get_action_codec(n)

        self.all_cells_mask = (1 << self.num_cells) - 1
        self.row_0_mask = (1 << n) - 1
        self.row_last_mask = ((1 << n) - 1) << ((n - 1) * n)
        self.not_bottom_row_mask = (1 << ((n - 1) * n)) - 1

        not_right = 0
        v_to_cell_bit: list[int] = []
        v_coords: list[tuple[int, int]] = []
        for r in range(n):
            for c in range(n - 1):
                bit = 1 << (r * n + c)
                not_right |= bit
                v_to_cell_bit.append(bit)
                v_coords.append((r, c))
        self.not_right_col_mask = not_right
        self.v_idx_to_cell_bit: tuple[int, ...] = tuple(v_to_cell_bit)
        self.v_coords: tuple[tuple[int, int], ...] = tuple(v_coords)

        h_coords: list[tuple[int, int]] = []
        for r in range(n - 1):
            for c in range(n):
                h_coords.append((r, c))
        self.h_coords: tuple[tuple[int, int], ...] = tuple(h_coords)

        # Deterministic 64-bit Zobrist tables (process-independent)
        rng = random.Random(0xDE700501 ^ (n * 0x9E3779B1) ^ (MOVEMENT_RULESET_VERSION << 32) ^ ACTION_SCHEMA_VERSION)
        self.z_p0: tuple[int, ...] = tuple(rng.getrandbits(64) for _ in range(self.num_cells))
        self.z_p1: tuple[int, ...] = tuple(rng.getrandbits(64) for _ in range(self.num_cells))
        self.z_h: tuple[int, ...] = tuple(rng.getrandbits(64) for _ in range(self.num_h_walls))
        self.z_v: tuple[int, ...] = tuple(rng.getrandbits(64) for _ in range(self.num_v_walls))
        self.z_side: int = rng.getrandbits(64)
        self.z_salt_w0: int = rng.getrandbits(64)
        self.z_salt_w1: int = rng.getrandbits(64)
        self.z_salt_rem: int = rng.getrandbits(64)
        self.z_salt_size: int = rng.getrandbits(64)

    def v_compact_to_cell_mask(self, v_walls: int) -> int:
        """Convert compact N*(N-1)-bit v_walls mask into cell-aligned N*N mask."""
        cell_mask = 0
        rem = v_walls
        table = self.v_idx_to_cell_bit
        while rem:
            lsb = rem & -rem
            idx = lsb.bit_length() - 1
            cell_mask |= table[idx]
            rem ^= lsb
        return cell_mask

    def compute_board_hash(
        self,
        p0_cell: int,
        p1_cell: int,
        w0: int,
        w1: int,
        h_walls: int,
        v_walls: int,
        current_player: int,
    ) -> int:
        h = self.z_salt_size ^ self.z_p0[p0_cell] ^ self.z_p1[p1_cell]
        h ^= _splitmix64(self.z_salt_w0 ^ w0)
        h ^= _splitmix64(self.z_salt_w1 ^ w1)
        if current_player == 1:
            h ^= self.z_side
        rem = h_walls
        zh = self.z_h
        while rem:
            lsb = rem & -rem
            h ^= zh[lsb.bit_length() - 1]
            rem ^= lsb
        rem = v_walls
        zv = self.z_v
        while rem:
            lsb = rem & -rem
            h ^= zv[lsb.bit_length() - 1]
            rem ^= lsb
        return h & _MASK64

    def mix_remaining_plies(self, board_hash: int, remaining_plies: int) -> int:
        return (board_hash ^ _splitmix64(self.z_salt_rem ^ remaining_plies)) & _MASK64


@lru_cache(maxsize=32)
def get_geometry(board_size: int) -> BoardGeometry:
    return BoardGeometry(board_size)


class GameState:
    """Immutable authoritative state of a Detour game.

    All rule enforcement, bitboard BFS, connectivity validation, Zobrist hashing,
    and serialization live here. Safe for hashing, dict keys, and multi-agent trees.
    """

    __slots__ = (
        "config",
        "_geom",
        "positions",
        "walls_remaining",
        "h_walls",
        "v_walls",
        "_v_cell_walls",
        "current_player",
        "ply",
        "outcome",
        "terminal_reason",
        "zobrist_board_hash",
        "zobrist_full_hash",
        "_legal_actions_cache",
        "_legal_indices_cache",
    )

    def __init__(
        self,
        config: GameConfig,
        positions: tuple[tuple[int, int], tuple[int, int]],
        walls_remaining: tuple[int, int],
        h_walls: int,
        v_walls: int,
        current_player: int,
        ply: int = 0,
        *,
        _v_cell_walls: int | None = None,
        _board_hash: int | None = None,
        _outcome: Outcome | None = None,
        _terminal_reason: TerminalReason | None = None,
    ) -> None:
        n = config.board_size
        geom = get_geometry(n)
        self.config = config
        self._geom = geom
        self.positions = positions
        self.walls_remaining = walls_remaining
        self.h_walls = h_walls
        self.v_walls = v_walls
        self._v_cell_walls = (
            geom.v_compact_to_cell_mask(v_walls)
            if _v_cell_walls is None
            else _v_cell_walls
        )
        self.current_player = current_player
        self.ply = ply
        self._legal_actions_cache: tuple[Action, ...] | None = None
        self._legal_indices_cache: tuple[int, ...] | None = None

        p0_cell = positions[0][0] * n + positions[0][1]
        p1_cell = positions[1][0] * n + positions[1][1]

        if _board_hash is None:
            self.zobrist_board_hash = geom.compute_board_hash(
                p0_cell,
                p1_cell,
                walls_remaining[0],
                walls_remaining[1],
                h_walls,
                v_walls,
                current_player,
            )
        else:
            self.zobrist_board_hash = _board_hash

        rem_plies = max(0, config.max_plies - ply)
        self.zobrist_full_hash = geom.mix_remaining_plies(
            self.zobrist_board_hash, rem_plies
        )

        if _outcome is not None and _terminal_reason is not None:
            self.outcome = _outcome
            self.terminal_reason = _terminal_reason
        else:
            outcome, reason = self._evaluate_terminal_status()
            self.outcome = outcome
            self.terminal_reason = reason

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in ("_legal_actions_cache", "_legal_indices_cache") and hasattr(self, name):
            raise AttributeError("GameState is immutable; construct a new state instead.")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("GameState is immutable.")

    @classmethod
    def initial(cls, config: GameConfig | None = None) -> GameState:
        """Create the canonical starting state for the given configuration."""
        cfg = config or GameConfig()
        return cls(
            config=cfg,
            positions=(cfg.start_position(0), cfg.start_position(1)),
            walls_remaining=(cfg.walls_per_player, cfg.walls_per_player),
            h_walls=0,
            v_walls=0,
            current_player=cfg.starting_player,
            ply=0,
            _v_cell_walls=0,
        )

    @classmethod
    def custom(
        cls,
        config: GameConfig,
        p0_pos: tuple[int, int],
        p1_pos: tuple[int, int],
        walls_remaining: tuple[int, int],
        h_walls: int = 0,
        v_walls: int = 0,
        current_player: int = 0,
        ply: int = 0,
        validate_structure: bool = True,
    ) -> GameState:
        """Construct and validate a custom game state (for tests, solver, board editor)."""
        n = config.board_size
        for idx, (r, c) in enumerate((p0_pos, p1_pos)):
            if not (0 <= r < n and 0 <= c < n):
                raise ValueError(f"Player {idx} position out of bounds: {(r, c)}")
        if p0_pos == p1_pos:
            raise ValueError(f"Players cannot occupy the same square: {p0_pos}")
        if p0_pos[0] == 0 and p1_pos[0] == n - 1:
            raise ValueError("Both players cannot have reached their goals in a valid game state.")
        if walls_remaining[0] < 0 or walls_remaining[1] < 0:
            raise ValueError(f"Negative wall inventory: {walls_remaining}")
        if current_player not in (0, 1):
            raise ValueError(f"current_player must be 0 or 1, got {current_player}")
        if ply < 0:
            raise ValueError(f"ply must be >= 0, got {ply}")
        geom = get_geometry(n)
        max_h = (1 << geom.num_h_walls) - 1
        max_v = (1 << geom.num_v_walls) - 1
        if h_walls < 0 or (h_walls & ~max_h):
            raise ValueError("h_walls contains out-of-range bits")
        if v_walls < 0 or (v_walls & ~max_v):
            raise ValueError("v_walls contains out-of-range bits")

        state = cls(
            config=config,
            positions=(p0_pos, p1_pos),
            walls_remaining=walls_remaining,
            h_walls=h_walls,
            v_walls=v_walls,
            current_player=current_player,
            ply=ply,
        )
        if validate_structure:
            if not state.has_path(0) or not state.has_path(1):
                raise ValueError(
                    "Invalid custom state: at least one player lacks a structural path to goal."
                )
        return state

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def board_size(self) -> int:
        return self.config.board_size

    @property
    def remaining_plies(self) -> int:
        return max(0, self.config.max_plies - self.ply)

    @property
    def is_terminal(self) -> bool:
        return self.outcome.is_terminal

    @property
    def winner(self) -> int | None:
        return self.outcome.winner

    @property
    def codec(self) -> ActionCodec:
        return self._geom.codec

    # ------------------------------------------------------------------
    # Equality & Hashing
    # ------------------------------------------------------------------

    def _identity_tuple(self) -> tuple[Any, ...]:
        return (
            self.config,
            self.positions,
            self.walls_remaining,
            self.h_walls,
            self.v_walls,
            self.current_player,
            self.ply,
        )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, GameState):
            return False
        return (
            self.zobrist_full_hash == other.zobrist_full_hash
            and self.ply == other.ply
            and self.current_player == other.current_player
            and self.positions == other.positions
            and self.walls_remaining == other.walls_remaining
            and self.h_walls == other.h_walls
            and self.v_walls == other.v_walls
            and self.config == other.config
        )

    def __hash__(self) -> int:
        return hash(self._identity_tuple())

    def __repr__(self) -> str:
        return (
            f"GameState(N={self.board_size}, ply={self.ply}/{self.config.max_plies}, "
            f"turn=P{self.current_player}, P0={self.positions[0]}(w={self.walls_remaining[0]}), "
            f"P1={self.positions[1]}(w={self.walls_remaining[1]}), outcome={self.outcome.name})"
        )

    # ------------------------------------------------------------------
    # Wall Queries
    # ------------------------------------------------------------------

    def has_h_wall(self, row: int, col: int) -> bool:
        n = self.config.board_size
        if not (0 <= row < n - 1 and 0 <= col < n):
            return False
        return bool((self.h_walls >> (row * n + col)) & 1)

    def has_v_wall(self, row: int, col: int) -> bool:
        n = self.config.board_size
        if not (0 <= row < n and 0 <= col < n - 1):
            return False
        return bool((self.v_walls >> (row * (n - 1) + col)) & 1)

    def list_h_walls(self) -> list[tuple[int, int]]:
        coords = self._geom.h_coords
        out: list[tuple[int, int]] = []
        rem = self.h_walls
        while rem:
            lsb = rem & -rem
            out.append(coords[lsb.bit_length() - 1])
            rem ^= lsb
        return out

    def list_v_walls(self) -> list[tuple[int, int]]:
        coords = self._geom.v_coords
        out: list[tuple[int, int]] = []
        rem = self.v_walls
        while rem:
            lsb = rem & -rem
            out.append(coords[lsb.bit_length() - 1])
            rem ^= lsb
        return out

    def is_edge_blocked(self, r1: int, c1: int, r2: int, c2: int) -> bool:
        """Return True if movement directly between orthogonal neighbors is blocked."""
        n = self.config.board_size
        if not (0 <= r1 < n and 0 <= c1 < n and 0 <= r2 < n and 0 <= c2 < n):
            return True
        dr = r2 - r1
        dc = c2 - c1
        if abs(dr) + abs(dc) != 1:
            return True
        if dr == 1:
            return self.has_h_wall(r1, c1)
        if dr == -1:
            return self.has_h_wall(r2, c2)
        if dc == 1:
            return self.has_v_wall(r1, c1)
        return self.has_v_wall(r2, c2)

    # ------------------------------------------------------------------
    # Bitboard BFS, Connectivity & Shortest Paths
    # ------------------------------------------------------------------

    def _open_masks(
        self, extra_h_bit: int = 0, extra_v_cell_bit: int = 0
    ) -> tuple[int, int]:
        geom = self._geom
        h_open_down = (~(self.h_walls | extra_h_bit)) & geom.not_bottom_row_mask
        v_open_right = (~(self._v_cell_walls | extra_v_cell_bit)) & geom.not_right_col_mask
        return h_open_down, v_open_right

    def _bitboard_has_path(
        self,
        start_cell: int,
        goal_mask: int,
        h_open_down: int,
        v_open_right: int,
    ) -> bool:
        start_bit = 1 << start_cell
        if start_bit & goal_mask:
            return True
        n = self.config.board_size
        visited = start_bit
        frontier = start_bit
        while frontier:
            nxt = (
                ((frontier & h_open_down) << n)
                | ((frontier >> n) & h_open_down)
                | ((frontier & v_open_right) << 1)
                | ((frontier >> 1) & v_open_right)
            ) & ~visited
            if nxt & goal_mask:
                return True
            if not nxt:
                return False
            visited |= nxt
            frontier = nxt
        return False

    def _bitboard_shortest_distance(
        self,
        start_cell: int,
        goal_mask: int,
        h_open_down: int,
        v_open_right: int,
        blocked_cells_mask: int = 0,
    ) -> int | None:
        start_bit = 1 << start_cell
        if start_bit & goal_mask:
            return 0
        n = self.config.board_size
        visited = start_bit | blocked_cells_mask
        frontier = start_bit
        dist = 0
        while frontier:
            dist += 1
            nxt = (
                ((frontier & h_open_down) << n)
                | ((frontier >> n) & h_open_down)
                | ((frontier & v_open_right) << 1)
                | ((frontier >> 1) & v_open_right)
            ) & ~visited
            if nxt & goal_mask:
                return dist
            if not nxt:
                return None
            visited |= nxt
            frontier = nxt
        return None

    def _bitboard_shortest_path_edge_masks(
        self, player: int
    ) -> tuple[int | None, int, int]:
        """Return (distance, h_wall_mask_on_path, v_wall_mask_on_path) for player.

        Ignores opponent pawn occupancy (structural path).
        """
        n = self.config.board_size
        geom = self._geom
        r, c = self.positions[player]
        start_cell = r * n + c
        goal_mask = geom.row_0_mask if player == 0 else geom.row_last_mask
        h_open_down, v_open_right = self._open_masks()

        start_bit = 1 << start_cell
        if start_bit & goal_mask:
            return 0, 0, 0

        visited = start_bit
        frontier = start_bit
        layers: list[int] = [start_bit]
        dist = 0
        while frontier:
            dist += 1
            nxt = (
                ((frontier & h_open_down) << n)
                | ((frontier >> n) & h_open_down)
                | ((frontier & v_open_right) << 1)
                | ((frontier >> 1) & v_open_right)
            ) & ~visited
            if not nxt:
                return None, 0, 0
            if nxt & goal_mask:
                layers.append(nxt & goal_mask)
                break
            visited |= nxt
            layers.append(nxt)
            frontier = nxt

        # Backtrack one shortest path and collect traversed H/V wall bitmasks
        cur = (layers[-1] & -layers[-1]).bit_length() - 1
        path_h = 0
        path_v = 0
        for d in range(dist - 1, -1, -1):
            prev_layer = layers[d]
            cr, cc = divmod(cur, n)
            # Came from UP (cur - n -> cur via H(cr-1, cc))
            if cr > 0 and ((h_open_down >> (cur - n)) & 1) and ((prev_layer >> (cur - n)) & 1):
                path_h |= 1 << (cur - n)
                cur = cur - n
            # Came from DOWN (cur + n -> cur via H(cr, cc))
            elif cr + 1 < n and ((h_open_down >> cur) & 1) and ((prev_layer >> (cur + n)) & 1):
                path_h |= 1 << cur
                cur = cur + n
            # Came from LEFT (cur - 1 -> cur via V(cr, cc-1))
            elif cc > 0 and ((v_open_right >> (cur - 1)) & 1) and ((prev_layer >> (cur - 1)) & 1):
                path_v |= 1 << (cr * (n - 1) + (cc - 1))
                cur = cur - 1
            # Came from RIGHT (cur + 1 -> cur via V(cr, cc))
            else:
                path_v |= 1 << (cr * (n - 1) + cc)
                cur = cur + 1

        return dist, path_h, path_v

    def has_path(self, player: int) -> bool:
        """Return True iff player retains a structural path to their goal row."""
        n = self.config.board_size
        geom = self._geom
        r, c = self.positions[player]
        goal_mask = geom.row_0_mask if player == 0 else geom.row_last_mask
        h_open_down, v_open_right = self._open_masks()
        return self._bitboard_has_path(r * n + c, goal_mask, h_open_down, v_open_right)

    def shortest_path_length(
        self, player: int, *, respect_opponent: bool = False
    ) -> int | None:
        """Compute BFS shortest-path distance to player's goal row.

        By default (respect_opponent=False), evaluates structural distance ignoring
        temporary opponent pawn occupancy. The tactical variant counts movement
        turns with the opponent stationary and walls fixed.
        """
        n = self.config.board_size
        geom = self._geom
        r, c = self.positions[player]
        goal_mask = geom.row_0_mask if player == 0 else geom.row_last_mask
        h_open_down, v_open_right = self._open_masks()
        if respect_opponent:
            path = self.shortest_path(player, respect_opponent=True)
            return None if path is None else len(path) - 1
        return self._bitboard_shortest_distance(
            r * n + c, goal_mask, h_open_down, v_open_right
        )

    def shortest_path(
        self, player: int, *, respect_opponent: bool = False
    ) -> list[tuple[int, int]] | None:
        """Reconstruct a shortest path to the goal row.

        With respect_opponent, each edge is one movement turn using a stationary
        opponent, possibly a jump or diagonal. Otherwise edges are structural.
        """
        n = self.config.board_size
        start = self.positions[player]
        goal_row = self.config.goal_row(player)
        if start[0] == goal_row:
            return [start]

        opponent = self.positions[1 - player]
        parents: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        q: deque[tuple[int, int]] = deque([start])

        # Prefer forward progress toward goal for clean deterministic paths
        dirs = (
            ((-1, 0), (0, -1), (0, 1), (1, 0))
            if player == 0
            else ((1, 0), (0, -1), (0, 1), (-1, 0))
        )

        goal_hit: tuple[int, int] | None = None
        while q:
            r, c = q.popleft()
            if respect_opponent:
                neighbors = self._movement_destinations((r, c), opponent).values()
            else:
                neighbors = ((r + dr, c + dc) for dr, dc in dirs
                             if not self.is_edge_blocked(r, c, r + dr, c + dc))
            for nxt in neighbors:
                nr, nc = nxt
                if nxt in parents:
                    continue
                parents[nxt] = (r, c)
                if nr == goal_row:
                    goal_hit = nxt
                    break
                q.append(nxt)
            if goal_hit is not None:
                break

        if goal_hit is None:
            return None

        path: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = goal_hit
        while cur is not None:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        return path

    def bfs_distances_to_goal(self, player: int) -> list[list[int | None]]:
        """Compute structural shortest distance from EVERY cell on the board to player's goal row.

        Useful for heuristic feature extraction (path redundancy, bottlenecks, wall impact).
        """
        n = self.config.board_size
        goal_row = self.config.goal_row(player)
        h_open_down, v_open_right = self._open_masks()
        dist: list[list[int | None]] = [[None] * n for _ in range(n)]
        q: deque[tuple[int, int]] = deque()
        for c in range(n):
            dist[goal_row][c] = 0
            q.append((goal_row, c))

        while q:
            r, c = q.popleft()
            d = dist[r][c]
            assert d is not None
            cell = r * n + c
            nd = d + 1
            if r > 0 and ((h_open_down >> (cell - n)) & 1) and dist[r - 1][c] is None:
                dist[r - 1][c] = nd
                q.append((r - 1, c))
            if r + 1 < n and ((h_open_down >> cell) & 1) and dist[r + 1][c] is None:
                dist[r + 1][c] = nd
                q.append((r + 1, c))
            if c > 0 and ((v_open_right >> (cell - 1)) & 1) and dist[r][c - 1] is None:
                dist[r][c - 1] = nd
                q.append((r, c - 1))
            if c + 1 < n and ((v_open_right >> cell) & 1) and dist[r][c + 1] is None:
                dist[r][c + 1] = nd
                q.append((r, c + 1))
        return dist

    # ------------------------------------------------------------------
    # Legal Action Generation & Validation
    # ------------------------------------------------------------------

    def _movement_destinations(
        self, start: tuple[int, int], opponent: tuple[int, int]
    ) -> dict[Direction, tuple[int, int]]:
        """Resolve movement edges for any hypothetical pawn square."""
        r, c = start
        destinations = {}
        for direction in CARDINAL_DIRECTIONS:
            dr, dc = direction.delta
            adjacent = (r + dr, c + dc)
            if self.is_edge_blocked(*start, *adjacent):
                continue
            if adjacent != opponent:
                destinations[direction] = adjacent
                continue
            straight = (r + 2 * dr, c + 2 * dc)
            if not self.is_edge_blocked(*opponent, *straight):
                destinations[direction] = straight
                continue
            # Straight landing is blocked by a wall or the boundary.
            for sr, sc in ((dc, -dr), (-dc, dr)):
                landing = (opponent[0] + sr, opponent[1] + sc)
                if not self.is_edge_blocked(*opponent, *landing):
                    diagonal = DIRECTION_BY_DELTA[(dr + sr, dc + sc)]
                    destinations[diagonal] = landing
        return destinations

    def movement_destinations(self, player: int | None = None) -> dict[Action, tuple[int, int]]:
        """Return legal movement actions and their actual landing squares."""
        if player is None:
            if self.is_terminal:
                return {}
            player = self.current_player
        destinations = self._movement_destinations(self.positions[player], self.positions[1 - player])
        return {self.codec.decode(int(d)): destinations[d] for d in sorted(destinations)}

    def resolve_movement(self, action: Action, player: int | None = None) -> tuple[int, int] | None:
        """Resolve a movement action, returning None when no such movement is legal."""
        if action.kind is not ActionType.MOVE:
            return None
        return self.movement_destinations(player).get(action)

    def describe_action(self, action: Action, *, include_landing: bool = False) -> str:
        """Display context-aware notation without changing the serialized action."""
        notation = action.to_notation()
        landing = self.resolve_movement(action)
        if landing is None:
            return notation
        r, c = self.positions[self.current_player]
        if abs(landing[0] - r) == 2 or abs(landing[1] - c) == 2:
            notation = "J:" + notation[2:]
        if include_landing:
            notation += f" ({landing[0]},{landing[1]})"
        return notation

    def describe_variation(self, actions: list[Action]) -> str:
        state = self
        labels = []
        for action in actions:
            if action not in state.legal_actions():
                break
            labels.append(state.describe_action(action))
            state = state.apply_action(action, validate=False)
        return " > ".join(labels)

    def legal_pawn_moves(self, player: int | None = None) -> list[Action]:
        """Return legal pawn moves for player (defaults to current_player)."""
        return list(self.movement_destinations(player))

    def _has_any_legal_pawn_move(self, player: int) -> bool:
        return bool(self._movement_destinations(self.positions[player], self.positions[1 - player]))

    def _has_any_legal_action_for(self, player: int) -> bool:
        """Fast check whether player has at least one legal move or wall placement."""
        if self._has_any_legal_pawn_move(player):
            return True
        if self.walls_remaining[player] <= 0:
            return False

        geom = self._geom
        n = self.config.board_size
        _, p0_h, p0_v = self._bitboard_shortest_path_edge_masks(0)
        _, p1_h, p1_v = self._bitboard_shortest_path_edge_masks(1)
        p0_cell = self.positions[0][0] * n + self.positions[0][1]
        p1_cell = self.positions[1][0] * n + self.positions[1][1]

        # Any empty H-wall not on either shortest path is immediately legal
        empty_h = ((1 << geom.num_h_walls) - 1) ^ self.h_walls
        if empty_h & ~(p0_h | p1_h):
            return True
        empty_v = ((1 << geom.num_v_walls) - 1) ^ self.v_walls
        if empty_v & ~(p0_v | p1_v):
            return True

        # Check remaining empty H-walls on shortest paths
        rem = empty_h
        while rem:
            lsb = rem & -rem
            h_open, v_open = self._open_masks(extra_h_bit=lsb)
            ok = True
            if p0_h & lsb:
                ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open, v_open)
            if ok and (p1_h & lsb):
                ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open, v_open)
            if ok:
                return True
            rem ^= lsb

        # Check remaining empty V-walls on shortest paths
        rem = empty_v
        v_table = geom.v_idx_to_cell_bit
        while rem:
            lsb = rem & -rem
            idx = lsb.bit_length() - 1
            h_open, v_open = self._open_masks(extra_v_cell_bit=v_table[idx])
            ok = True
            if p0_v & lsb:
                ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open, v_open)
            if ok and (p1_v & lsb):
                ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open, v_open)
            if ok:
                return True
            rem ^= lsb

        return False

    def _evaluate_terminal_status(self) -> tuple[Outcome, TerminalReason]:
        n = self.config.board_size
        if self.positions[0][0] == 0:
            return Outcome.WIN_P0, TerminalReason.GOAL_REACHED
        if self.positions[1][0] == n - 1:
            return Outcome.WIN_P1, TerminalReason.GOAL_REACHED
        if self.ply >= self.config.max_plies:
            return Outcome.DRAW, TerminalReason.MAX_PLIES_REACHED
        if not self._has_any_legal_action_for(self.current_player):
            winner_outcome = (
                Outcome.WIN_P1 if self.current_player == 0 else Outcome.WIN_P0
            )
            return winner_outcome, TerminalReason.NO_LEGAL_ACTIONS
        return Outcome.ONGOING, TerminalReason.NONE

    def check_action_legality(self, action: Action) -> tuple[bool, str]:
        """Validate a single action and return (is_legal, reason_message)."""
        if self.outcome.is_terminal:
            return False, f"Game is already over ({self.outcome.name})."

        n = self.config.board_size
        p = self.current_player
        r, c = self.positions[p]

        if action.kind is ActionType.MOVE:
            if self.resolve_movement(action) is None:
                return False, "Illegal movement: blocked edge, boundary, or unavailable jump/diagonal."
            return True, "Legal move."

        if self.walls_remaining[p] <= 0:
            return False, f"Player {p} has no walls remaining."

        geom = self._geom
        p0_cell = self.positions[0][0] * n + self.positions[0][1]
        p1_cell = self.positions[1][0] * n + self.positions[1][1]

        if action.kind is ActionType.WALL_H:
            wr, wc = action.row, action.col
            if not (0 <= wr < n - 1 and 0 <= wc < n):
                return False, f"Horizontal wall ({wr}, {wc}) is out of bounds."
            bit = 1 << (wr * n + wc)
            if self.h_walls & bit:
                return False, "A horizontal wall already exists on that edge."
            h_open, v_open = self._open_masks(extra_h_bit=bit)
            p0_ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open, v_open)
            p1_ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open, v_open)
            if not p0_ok and not p1_ok:
                return False, "Illegal wall: blocks paths for both players."
            if not p0_ok:
                return False, "Illegal wall: blocks Player 0's path to goal."
            if not p1_ok:
                return False, "Illegal wall: blocks Player 1's path to goal."
            return True, "Legal horizontal wall."

        if action.kind is ActionType.WALL_V:
            wr, wc = action.row, action.col
            if not (0 <= wr < n and 0 <= wc < n - 1):
                return False, f"Vertical wall ({wr}, {wc}) is out of bounds."
            idx = wr * (n - 1) + wc
            bit = 1 << idx
            if self.v_walls & bit:
                return False, "A vertical wall already exists on that edge."
            h_open, v_open = self._open_masks(extra_v_cell_bit=geom.v_idx_to_cell_bit[idx])
            p0_ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open, v_open)
            p1_ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open, v_open)
            if not p0_ok and not p1_ok:
                return False, "Illegal wall: blocks paths for both players."
            if not p0_ok:
                return False, "Illegal wall: blocks Player 0's path to goal."
            if not p1_ok:
                return False, "Illegal wall: blocks Player 1's path to goal."
            return True, "Legal vertical wall."

        return False, f"Unknown action kind: {action.kind}"

    def is_legal_action(self, action: Action) -> bool:
        return self.check_action_legality(action)[0]

    def legal_action_indices(self) -> tuple[int, ...]:
        """Return tuple of canonical integer action indices legal in this state.

        Uses exact shortest-path edge filtering: any empty wall edge not lying on
        either player's shortest path is mathematically guaranteed to preserve
        connectivity in O(1); bitboard BFS runs only for edges on shortest paths.
        """
        if self._legal_indices_cache is not None:
            return self._legal_indices_cache
        if self.outcome.is_terminal:
            self._legal_indices_cache = ()
            self._legal_actions_cache = ()
            return ()

        n = self.config.board_size
        geom = self._geom
        p = self.current_player
        h_open_base, v_open_base = self._open_masks()
        indices = [int(direction) for direction in sorted(
            self._movement_destinations(self.positions[p], self.positions[1 - p])
        )]

        if self.walls_remaining[p] > 0:
            _, p0_h, p0_v = self._bitboard_shortest_path_edge_masks(0)
            _, p1_h, p1_v = self._bitboard_shortest_path_edge_masks(1)
            p0_cell = self.positions[0][0] * n + self.positions[0][1]
            p1_cell = self.positions[1][0] * n + self.positions[1][1]
            h_offset = geom.codec.h_offset
            v_offset = geom.codec.v_offset

            # Horizontal walls
            empty_h = ((1 << geom.num_h_walls) - 1) ^ self.h_walls
            rem = empty_h
            while rem:
                lsb = rem & -rem
                idx = lsb.bit_length() - 1
                need0 = bool(p0_h & lsb)
                need1 = bool(p1_h & lsb)
                if not need0 and not need1:
                    indices.append(h_offset + idx)
                else:
                    h_open = h_open_base & ~lsb
                    ok = True
                    if need0:
                        ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open, v_open_base)
                    if ok and need1:
                        ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open, v_open_base)
                    if ok:
                        indices.append(h_offset + idx)
                rem ^= lsb

            # Vertical walls
            empty_v = ((1 << geom.num_v_walls) - 1) ^ self.v_walls
            v_table = geom.v_idx_to_cell_bit
            rem = empty_v
            while rem:
                lsb = rem & -rem
                idx = lsb.bit_length() - 1
                need0 = bool(p0_v & lsb)
                need1 = bool(p1_v & lsb)
                if not need0 and not need1:
                    indices.append(v_offset + idx)
                else:
                    v_open = v_open_base & ~v_table[idx]
                    ok = True
                    if need0:
                        ok = self._bitboard_has_path(p0_cell, geom.row_0_mask, h_open_base, v_open)
                    if ok and need1:
                        ok = self._bitboard_has_path(p1_cell, geom.row_last_mask, h_open_base, v_open)
                    if ok:
                        indices.append(v_offset + idx)
                rem ^= lsb

        result = tuple(indices)
        self._legal_indices_cache = result
        return result

    def legal_actions(self) -> tuple[Action, ...]:
        """Return tuple of all legal Action objects in canonical index order."""
        if self._legal_actions_cache is not None:
            return self._legal_actions_cache
        codec = self._geom.codec
        actions = tuple(codec.decode(idx) for idx in self.legal_action_indices())
        self._legal_actions_cache = actions
        return actions

    def legal_action_mask(self) -> list[bool]:
        """Return boolean mask of length action_space_size for legal actions."""
        mask = [False] * self.config.action_space_size
        for idx in self.legal_action_indices():
            mask[idx] = True
        return mask

    # ------------------------------------------------------------------
    # State Transitions
    # ------------------------------------------------------------------

    def apply_action(self, action: Action, *, validate: bool = True) -> GameState:
        """Apply an action and return the new immutable GameState."""
        if validate:
            ok, msg = self.check_action_legality(action)
            if not ok:
                raise ValueError(f"Illegal action {action.to_notation()}: {msg}")

        n = self.config.board_size
        geom = self._geom
        p = self.current_player
        next_p = 1 - p
        new_ply = self.ply + 1

        p0_pos, p1_pos = self.positions
        w0, w1 = self.walls_remaining
        h_walls = self.h_walls
        v_walls = self.v_walls
        v_cell_walls = self._v_cell_walls
        board_hash = self.zobrist_board_hash ^ geom.z_side

        if action.kind is ActionType.MOVE:
            landing = self.resolve_movement(action)
            if landing is None:
                raise ValueError(f"Illegal movement {action.to_notation()}")
            old_r, old_c = self.positions[p]
            new_r, new_c = landing
            old_cell = old_r * n + old_c
            new_cell = new_r * n + new_c
            if p == 0:
                p0_pos = (new_r, new_c)
                board_hash ^= geom.z_p0[old_cell] ^ geom.z_p0[new_cell]
            else:
                p1_pos = (new_r, new_c)
                board_hash ^= geom.z_p1[old_cell] ^ geom.z_p1[new_cell]
        elif action.kind is ActionType.WALL_H:
            idx = action.row * n + action.col
            h_walls |= 1 << idx
            board_hash ^= geom.z_h[idx]
            if p == 0:
                board_hash ^= _splitmix64(geom.z_salt_w0 ^ w0) ^ _splitmix64(geom.z_salt_w0 ^ (w0 - 1))
                w0 -= 1
            else:
                board_hash ^= _splitmix64(geom.z_salt_w1 ^ w1) ^ _splitmix64(geom.z_salt_w1 ^ (w1 - 1))
                w1 -= 1
        else:
            idx = action.row * (n - 1) + action.col
            v_walls |= 1 << idx
            v_cell_walls |= geom.v_idx_to_cell_bit[idx]
            board_hash ^= geom.z_v[idx]
            if p == 0:
                board_hash ^= _splitmix64(geom.z_salt_w0 ^ w0) ^ _splitmix64(geom.z_salt_w0 ^ (w0 - 1))
                w0 -= 1
            else:
                board_hash ^= _splitmix64(geom.z_salt_w1 ^ w1) ^ _splitmix64(geom.z_salt_w1 ^ (w1 - 1))
                w1 -= 1

        board_hash &= _MASK64

        return GameState(
            config=self.config,
            positions=(p0_pos, p1_pos),
            walls_remaining=(w0, w1),
            h_walls=h_walls,
            v_walls=v_walls,
            current_player=next_p,
            ply=new_ply,
            _v_cell_walls=v_cell_walls,
            _board_hash=board_hash,
        )

    def apply_action_index(self, action_index: int, *, validate: bool = True) -> GameState:
        """Apply an action given by its canonical integer index."""
        return self.apply_action(self._geom.codec.decode(action_index), validate=validate)

    # ------------------------------------------------------------------
    # Value Helpers
    # ------------------------------------------------------------------

    def terminal_value_for(self, player: int) -> float:
        """Return exact terminal utility in {-1.0, 0.0, +1.0} from player's perspective."""
        if not self.outcome.is_terminal:
            raise ValueError("State is not terminal.")
        if self.outcome is Outcome.DRAW:
            return 0.0
        return 1.0 if self.outcome.winner == player else -1.0

    # ------------------------------------------------------------------
    # Serialization & ASCII Visualization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "positions": [list(self.positions[0]), list(self.positions[1])],
            "walls_remaining": [self.walls_remaining[0], self.walls_remaining[1]],
            "h_walls": self.h_walls,
            "v_walls": self.v_walls,
            "current_player": self.current_player,
            "ply": self.ply,
            "outcome": self.outcome.name,
            "terminal_reason": self.terminal_reason.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameState:
        cfg = GameConfig.from_dict(data["config"])
        p0 = (int(data["positions"][0][0]), int(data["positions"][0][1]))
        p1 = (int(data["positions"][1][0]), int(data["positions"][1][1]))
        w = (int(data["walls_remaining"][0]), int(data["walls_remaining"][1]))
        state = cls.custom(
            config=cfg,
            p0_pos=p0,
            p1_pos=p1,
            walls_remaining=w,
            h_walls=int(data["h_walls"]),
            v_walls=int(data["v_walls"]),
            current_player=int(data["current_player"]),
            ply=int(data["ply"]),
            validate_structure=True,
        )
        if data.get("outcome", state.outcome.name) != state.outcome.name or data.get("terminal_reason", state.terminal_reason.value) != state.terminal_reason.value:
            raise ValueError("Serialized terminal status disagrees with the reconstructed game state.")
        return state

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> GameState:
        return cls.from_dict(json.loads(payload))

    def render_ascii(self) -> str:
        """Render a clear text representation of the board for debugging and CLI."""
        n = self.config.board_size
        lines: list[str] = []
        header = "   " + " ".join(f" {c} " for c in range(n))
        lines.append(header)
        lines.append("  +" + "---+" * n)
        for r in range(n):
            row_str = f"{r} |"
            for c in range(n):
                if (r, c) == self.positions[0]:
                    cell_txt = " 0 "
                elif (r, c) == self.positions[1]:
                    cell_txt = " 1 "
                else:
                    cell_txt = " . "
                if c < n - 1:
                    sep = "#" if self.has_v_wall(r, c) else " "
                else:
                    sep = "|"
                row_str += cell_txt + sep
            lines.append(row_str)
            if r < n - 1:
                h_line = "  +"
                for c in range(n):
                    seg = "===" if self.has_h_wall(r, c) else "   "
                    h_line += seg + "+"
                lines.append(h_line)
        lines.append("  +" + "---+" * n)
        lines.append(
            f"Ply {self.ply}/{self.config.max_plies} | Turn: P{self.current_player} | "
            f"Walls P0:{self.walls_remaining[0]} P1:{self.walls_remaining[1]} | "
            f"Status: {self.outcome.name} ({self.terminal_reason.value})"
        )
        return "\n".join(lines)
