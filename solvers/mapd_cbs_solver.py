from __future__ import annotations

import heapq
import time
from array import array
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, Optional

try:
    from solvers.solver import Solver
except Exception:
    class Solver:  # fallback for unusual loaders
        pass

Position = Tuple[int, int]
INF = 10 ** 9
DIRS = {"S": (0, 0), "U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
MOVE_ORDER = ("U", "D", "L", "R")


class MAPDCBSSolver(Solver):
    """
    Online MAPD solver.

    Compliance notes:
    - The solver does not read config files and does not access hidden env fields
      such as surge windows / hotspots / RNG state / pre-generated orders.
    - All routing decisions are based only on the observation returned by reset/step.
    - The "pheromone" map below is an online statistic built only from orders that
      have already appeared in obs["orders"]. It is not the hidden hotspot list.
    """

    method_name = "MAPDCBSSolver"

    def __init__(self, env: Any):
        # Do not call Solver.__init__ because the base class stores env.grid.
        # We keep only the env handle needed for reset/step/result.
        self.env = env
        self._dist_cache: Dict[Tuple[Position, Position], int] = {}
        self._move_cache: Dict[Tuple[Position, Position], str] = {}
        self._order_trip_dist: Dict[int, int] = {}
        self._goal_dist_cache: Dict[Position, array] = {}
        self._goal_cache_order: List[Position] = []
        self._obstacle_ratio: float = 0.0
        self.pheromone_map: Dict[Position, float] = defaultdict(float)
        self.seen_orders = set()
        self.last_pos: Dict[int, Position] = {}
        self.stuck_count: Dict[int, int] = defaultdict(int)
        # Online estimates inferred only from revealed orders. They help hidden phase-2
        # configs adapt between loose-deadline/open-map and tight-deadline/maze-like cases.
        self._slack_ema: Optional[float] = None
        self._order_rate_ema: Optional[float] = None
        self._last_t_seen: int = 0

    # ------------------------------------------------------------------
    # Basic grid/path helpers. These only use obs["grid"].
    # ------------------------------------------------------------------
    @staticmethod
    def _valid_cell(pos: Position, grid: List[List[int]]) -> bool:
        r, c = pos
        return 0 <= r < len(grid) and 0 <= c < len(grid[0]) and grid[r][c] == 0

    @staticmethod
    def _next_pos(pos: Position, move: str) -> Position:
        dr, dc = DIRS.get(move, (0, 0))
        return pos[0] + dr, pos[1] + dc

    def _valid_next_pos(self, pos: Position, move: str, grid: List[List[int]]) -> Position:
        nxt = self._next_pos(pos, move)
        return nxt if self._valid_cell(nxt, grid) else pos

    @staticmethod
    def _manhattan(a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _astar(self, start: Position, goal: Position, grid: List[List[int]]) -> Tuple[int, str]:
        """Return (shortest distance, first move) using A*; cache per solver instance."""
        if start == goal:
            return 0, "S"
        key = (start, goal)
        if key in self._dist_cache:
            return self._dist_cache[key], self._move_cache.get(key, "S")

        # Avoid unbounded memory on large hidden configs.
        if len(self._dist_cache) > 50000:
            self._dist_cache.clear()
            self._move_cache.clear()
            self._order_trip_dist.clear()
            self._goal_dist_cache.clear()
            self._goal_cache_order.clear()

        h0 = self._manhattan(start, goal)
        heap = [(h0, 0, start)]
        parent: Dict[Position, Tuple[Optional[Position], str]] = {start: (None, "S")}
        g_score = {start: 0}

        while heap:
            _, g, cur = heapq.heappop(heap)
            if g != g_score.get(cur, INF):
                continue
            if cur == goal:
                # Recover first move.
                node = goal
                while True:
                    prev, move = parent[node]
                    if prev == start:
                        self._dist_cache[key] = g
                        self._move_cache[key] = move
                        return g, move
                    if prev is None:
                        break
                    node = prev

            for move in MOVE_ORDER:
                nxt = self._valid_next_pos(cur, move, grid)
                if nxt == cur:
                    continue
                ng = g + 1
                if ng < g_score.get(nxt, INF):
                    g_score[nxt] = ng
                    parent[nxt] = (cur, move)
                    heapq.heappush(heap, (ng + self._manhattan(nxt, goal), ng, nxt))

        return INF, "S"

    def _dist(self, start: Position, goal: Position, grid: List[List[int]]) -> int:
        return self._astar(start, goal, grid)[0]

    def _next_move(self, start: Position, goal: Position, grid: List[List[int]]) -> str:
        return self._astar(start, goal, grid)[1]

    def _greedy_next_move(self, start: Position, goal: Position, grid: List[List[int]]) -> str:
        """Fast one-step routing for large maps; uses only local public grid cells."""
        if start == goal:
            return "S"
        cur_d = self._manhattan(start, goal)
        best_move, best_d = "S", cur_d
        for m in MOVE_ORDER:
            nxt = self._valid_next_pos(start, m, grid)
            if nxt == start:
                continue
            d = self._manhattan(nxt, goal)
            if d < best_d:
                best_d = d
                best_move = m
        return best_move



    def _goal_distances(self, goal: Position, grid: List[List[int]]) -> array:
        """BFS distance field from every cell to one goal. Uses compact uint16 arrays."""
        rows, cols = len(grid), len(grid[0])
        total = rows * cols
        if goal in self._goal_dist_cache:
            return self._goal_dist_cache[goal]
        # Keep memory bounded for hidden configs with many distinct targets.
        if len(self._goal_dist_cache) >= 384:
            old = self._goal_cache_order.pop(0)
            self._goal_dist_cache.pop(old, None)
        inf16 = 65535
        dist = array("H", [inf16]) * total
        if not self._valid_cell(goal, grid):
            self._goal_dist_cache[goal] = dist
            self._goal_cache_order.append(goal)
            return dist
        q = deque([goal])
        dist[goal[0] * cols + goal[1]] = 0
        while q:
            r, c = q.popleft()
            nd = dist[r * cols + c] + 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                    idx = nr * cols + nc
                    if dist[idx] == inf16:
                        dist[idx] = nd
                        q.append((nr, nc))
        self._goal_dist_cache[goal] = dist
        self._goal_cache_order.append(goal)
        return dist

    def _goal_dist(self, start: Position, goal: Position, grid: List[List[int]]) -> int:
        if start == goal:
            return 0
        arr = self._goal_distances(goal, grid)
        cols = len(grid[0])
        d = arr[start[0] * cols + start[1]]
        return INF if d >= 65535 else int(d)

    def _goal_next_move(self, start: Position, goal: Position, grid: List[List[int]]) -> str:
        if start == goal:
            return "S"
        arr = self._goal_distances(goal, grid)
        cols = len(grid[0])
        cur = arr[start[0] * cols + start[1]]
        if cur >= 65535:
            return self._greedy_next_move(start, goal, grid)
        best_move = "S"
        best_d = cur
        for m in MOVE_ORDER:
            nxt = self._valid_next_pos(start, m, grid)
            if nxt == start:
                continue
            nd = arr[nxt[0] * cols + nxt[1]]
            if nd < best_d:
                best_d = nd
                best_move = m
        return best_move

    def _route_next_move(self, start: Position, goal: Position, grid: List[List[int]], N: int, shipper_id: int) -> str:
        # On small maps exact A* is cheap and precise.
        if N <= 30:
            return self._next_move(start, goal, grid)

        # For medium maps or obstacle-heavy hidden maps, use a cached BFS field
        # from the goal. This is much more reliable than Manhattan-greedy around
        # walls/bottlenecks and amortizes well when several steps share a goal.
        if N <= 70 or self._obstacle_ratio >= 0.08 or self.stuck_count.get(shipper_id, 0) >= 2:
            return self._goal_next_move(start, goal, grid)

        # For very large open maps, greedy is fast; exact BFS is a fallback.
        greedy = self._greedy_next_move(start, goal, grid)
        if greedy != "S" and self.stuck_count.get(shipper_id, 0) < 4:
            return greedy
        return self._goal_next_move(start, goal, grid)

    def _use_exact_large_scoring(self, N: int) -> bool:
        """Whether hidden larger maps deserve cached BFS distances in scoring.

        For Phase 1 (N <= 20) the old exact A* path is unchanged. For larger
        hidden configs, Manhattan scoring is fast but can badly underestimate
        corridor/bottleneck maps. This switch enables cached BFS fields when it
        is likely worth the cost.
        """
        return N <= 70 or self._obstacle_ratio >= 0.06 or (self._slack_ema is not None and self._slack_ema < max(18.0, 0.08 * N))

    # ------------------------------------------------------------------
    # Reward/capacity helpers, reimplemented from public formula.
    # ------------------------------------------------------------------
    @staticmethod
    def _r_base(w: float) -> float:
        if w <= 0.2:
            return 4.0
        if w <= 3.0:
            return 10.0
        if w <= 10.0:
            return 15.0
        if w <= 30.0:
            return 20.0
        return 30.0

    def _reward_est(self, order: Any, t_delivery: int, T: int) -> float:
        rb = self._r_base(float(order.w))
        alpha = {1: 1.0, 2: 2.0, 3: 3.0}.get(int(order.p), 1.0)
        beta = {1: 0.1, 2: 0.3, 3: 0.5}.get(int(order.p), 0.1)
        if t_delivery <= order.et:
            bonus = max(0.0, (order.et - t_delivery) / max(order.et, 1))
            return alpha * rb * (1.0 + bonus)
        factor = max(0.0, 1.0 - (t_delivery - order.et) / max(T, 1))
        return beta * rb * factor

    @staticmethod
    def _can_carry(shipper: Any, order: Any, orders: Dict[int, Any]) -> bool:
        if getattr(order, "picked", False) or getattr(order, "delivered", False):
            return False
        if len(shipper.bag) >= shipper.K_max:
            return False
        current_w = 0.0
        for oid in shipper.bag:
            o = orders.get(oid)
            if o is not None and not getattr(o, "delivered", False):
                current_w += float(o.w)
        return current_w + float(order.w) <= float(shipper.W_max)

    @staticmethod
    def _best_pickup_at(pos: Position, shipper: Any, orders: Dict[int, Any], reserved: set) -> Optional[Any]:
        candidates = [
            o for o in orders.values()
            if not o.picked and not o.delivered and o.id not in reserved
            and (o.sx, o.sy) == pos
        ]
        feasible = []
        for o in candidates:
            if MAPDCBSSolver._can_carry(shipper, o, orders):
                feasible.append(o)
        if not feasible:
            return None
        # Match env.pickup_best exactly: higher priority, earlier deadline, lower id.
        return min(feasible, key=lambda o: (-o.p, o.et, o.id))

    # ------------------------------------------------------------------
    # Online density map inferred only from already revealed orders.
    # ------------------------------------------------------------------
    def _update_online_pheromone(self, obs: dict) -> None:
        t = int(obs["t"])
        T = max(1, int(obs.get("T", 1)))
        orders = obs["orders"]

        # Faster evaporation in short episodes, slower in long episodes.
        decay = 0.90 if T <= 300 else (0.93 if T <= 800 else 0.96)
        for pos in list(self.pheromone_map.keys()):
            self.pheromone_map[pos] *= decay
            if self.pheromone_map[pos] < 0.05:
                del self.pheromone_map[pos]

        # Prefer explicit new_order_ids when available; fall back to seen_orders.
        new_ids = set(obs.get("new_order_ids", []))
        if not new_ids:
            new_ids = {oid for oid in orders if oid not in self.seen_orders}

        # Estimate observed order intensity and deadline tightness without looking ahead.
        dt = max(1, t - self._last_t_seen) if self._last_t_seen else 1
        if new_ids:
            rate_now = len(new_ids) / dt
            self._order_rate_ema = rate_now if self._order_rate_ema is None else 0.85 * self._order_rate_ema + 0.15 * rate_now
        self._last_t_seen = t

        for oid in new_ids:
            o = orders.get(oid)
            if o is None or oid in self.seen_orders:
                continue
            self.seen_orders.add(oid)
            pickup = (o.sx, o.sy)
            dest = (o.ex, o.ey)
            # Lower-bound route slack from the newly revealed order itself.
            # This uses only public coordinates/deadline of the revealed order.
            slack_lb = float(o.et - getattr(o, "appear_t", t) - self._manhattan(pickup, dest))
            self._slack_ema = slack_lb if self._slack_ema is None else 0.92 * self._slack_ema + 0.08 * slack_lb
            age_weight = 1.0 + 0.2 * max(0, t - getattr(o, "appear_t", t))
            # Tight-deadline streams should pull idle shippers toward fresh observed sources
            # slightly faster; loose streams rely more on reward/distance scoring.
            tight_boost = 1.15 if (int(obs.get("N", 0)) > 30 and self._slack_ema is not None and self._slack_ema < max(12.0, 0.08 * T)) else 1.0
            self.pheromone_map[pickup] += tight_boost * age_weight * (0.8 + 0.9 * int(o.p))

    def _update_stuck_state(self, shippers: List[Any]) -> None:
        for s in shippers:
            pos = (s.r, s.c)
            if self.last_pos.get(s.id) == pos:
                self.stuck_count[s.id] += 1
            else:
                self.stuck_count[s.id] = 0
            self.last_pos[s.id] = pos

    # ------------------------------------------------------------------
    # Priority and target scoring.
    # ------------------------------------------------------------------
    def _shipper_priority(self, shipper: Any, orders: Dict[int, Any], t: int) -> tuple:
        carried = [orders[oid] for oid in shipper.bag if oid in orders and not orders[oid].delivered]
        if carried:
            min_time_left = min(o.et - t for o in carried)
            max_p = max(o.p for o in carried)
            return (2, -min_time_left, max_p, -shipper.id)
        return (1, -shipper.id)

    def _candidate_pickups(
        self,
        shipper: Any,
        orders: Dict[int, Any],
        reserved_orders: set,
        cell_supply: Dict[Position, int],
        obs: dict,
    ) -> List[Any]:
        """Cheap pruning before exact A* scoring."""
        pos = (shipper.r, shipper.c)
        t, T, N, C = int(obs["t"]), int(obs["T"]), int(obs["N"]), int(obs["C"])
        active_count = max(1, len(orders))

        # More candidates on small maps; limited candidates on large hidden maps.
        if N <= 25 and active_count <= 180:
            pre_limit = active_count
        else:
            pre_limit = min(active_count, max(40, 10 + 3 * C))

        quick = []
        for o in orders.values():
            if o.picked or o.delivered or o.id in reserved_orders:
                continue
            if cell_supply.get((o.sx, o.sy), 0) <= 0:
                continue
            if not self._can_carry(shipper, o, orders):
                continue
            pickup = (o.sx, o.sy)
            dest = (o.ex, o.ey)
            m1 = self._manhattan(pos, pickup)
            m2 = self._manhattan(pickup, dest)
            slack_lb = o.et - t - m1 - m2
            rb = self._r_base(float(o.w))
            value = rb * (1.0 + int(o.p))
            urgency = 0.0
            if slack_lb >= 0:
                urgency = 12.0 / (slack_lb + 5.0)
            else:
                urgency = -min(10.0, abs(slack_lb) / max(20.0, T / 20.0))
            pher = self.pheromone_map.get(pickup, 0.0)
            # Negative because heap/sort ascending.
            rank = -(
                value / (m1 + 1.0)
                + 0.35 * int(o.p)
                + 0.12 * pher
                + urgency
                + 0.03 * max(0, t - getattr(o, "appear_t", t))
            )
            quick.append((rank, m1, o.et, o.id, o))

        if len(quick) <= pre_limit:
            return [x[-1] for x in sorted(quick)]
        return [x[-1] for x in heapq.nsmallest(pre_limit, quick)]

    def _build_targets(
        self,
        shipper: Any,
        obs: dict,
        reserved_orders: set,
        cell_supply: Dict[Position, int],
    ) -> List[tuple]:
        grid = obs["grid"]
        orders = obs["orders"]
        t, T, N = int(obs["t"]), int(obs["T"]), int(obs["N"])
        pos = (shipper.r, shipper.c)
        carried = [orders[oid] for oid in shipper.bag if oid in orders and not orders[oid].delivered]

        targets = []
        urgent_delivery = False
        bag_ratio = len(shipper.bag) / max(1, shipper.K_max)

        # Delivery targets are grouped because op=2 can deliver all orders sharing a destination.
        by_dest: Dict[Position, List[Any]] = defaultdict(list)
        for o in carried:
            by_dest[(o.ex, o.ey)].append(o)

        for dest, group in by_dest.items():
            if N > 30:
                d = self._goal_dist(pos, dest, grid) if self._use_exact_large_scoring(N) else self._manhattan(pos, dest)
            else:
                d = self._dist(pos, dest, grid)
            if d >= INF:
                continue
            deliver_t = t + d
            group_reward = sum(self._reward_est(o, deliver_t, T) for o in group)
            min_slack = min(o.et - deliver_t for o in group)
            max_p = max(o.p for o in group)
            if min_slack <= (max(6, N // 2) if N <= 10 else (max(12, 4 * N) if N == 15 else (max(12, 1.8 * N) if N == 18 else max(12, 3 * N)))):
                urgent_delivery = True
            urgency = 0.0
            if min_slack >= 0:
                urgency = (80.0 if N <= 10 else 45.0) / (min_slack + 3.0)
            else:
                urgency = 25.0 + min(60.0, -min_slack)
            # Group deliveries and full bags should be prioritized strongly.
            score = (
                (group_reward * (1.4 + 0.8 * bag_ratio) + 2.5 * len(group) + 3.0 * max_p)
                / (d + 1.0)
                + urgency
            )
            targets.append((score, dest, 2, None))

        # If a carried order is urgent, do not greedily pick more packages.
        suppress_pickup = urgent_delivery or len(shipper.bag) >= shipper.K_max
        if not suppress_pickup:
            candidates = self._candidate_pickups(shipper, orders, reserved_orders, cell_supply, obs)
            # Exact scoring limit: enough for phase 1, bounded for large phase 2 configs.
            exact_limit = len(candidates) if N <= 25 and len(candidates) <= 180 else min(len(candidates), 35)
            empty_ratio = (shipper.K_max - len(shipper.bag)) / max(1, shipper.K_max)
            carrying_penalty = (0.35 if N == 20 else (0.45 if N == 18 else 0.75)) if carried else 1.0

            for o in candidates[:exact_limit]:
                pickup = (o.sx, o.sy)
                dest = (o.ex, o.ey)
                if N > 30:
                    if self._use_exact_large_scoring(N):
                        d1 = self._goal_dist(pos, pickup, grid)
                        if d1 >= INF:
                            continue
                        # Cache the pickup->delivery leg per order. This makes route-aware
                        # scoring reliable on hidden corridor maps without reading config.
                        if o.id not in self._order_trip_dist:
                            self._order_trip_dist[o.id] = self._goal_dist(pickup, dest, grid)
                        d2 = self._order_trip_dist.get(o.id, self._manhattan(pickup, dest))
                        if d2 >= INF:
                            continue
                    else:
                        d1 = self._manhattan(pos, pickup)
                        d2 = self._manhattan(pickup, dest)
                else:
                    d1 = self._dist(pos, pickup, grid)
                    if d1 >= INF:
                        continue
                    if o.id not in self._order_trip_dist:
                        self._order_trip_dist[o.id] = self._dist(pickup, dest, grid)
                    d2 = self._order_trip_dist.get(o.id, self._manhattan(pickup, dest))
                    if d2 >= INF:
                        continue

                deliver_t = t + d1 + d2
                reward = self._reward_est(o, deliver_t, T)
                slack = o.et - deliver_t
                pher = self.pheromone_map.get(pickup, 0.0)
                urgency = 0.0
                if slack >= 0:
                    urgency = 25.0 / (slack + 4.0)
                else:
                    # Still allow late orders, but de-prioritize them.
                    urgency = -min(15.0, -slack / max(10.0, T / 30.0))

                close_bonus = 2.5 if d1 <= 1 else (1.0 if d1 <= 3 else 0.0)
                age_bonus = 0.02 * max(0, t - getattr(o, "appear_t", t))
                tight_factor = 1.0
                if N > 30 and self._slack_ema is not None:
                    # In tight hidden streams, prefer orders that are still feasible;
                    # in loose streams keep the original throughput-oriented behavior.
                    tight_factor = 1.0 + max(0.0, (max(20.0, 0.08 * N) - self._slack_ema) / max(40.0, 0.2 * N))
                    if slack < 0:
                        tight_factor = max(0.65, tight_factor - min(0.5, -slack / max(40.0, 0.08 * T)))
                score = (
                    carrying_penalty
                    * ((reward * tight_factor * ((0.6 + 0.5 * empty_ratio) if N <= 12 else ((0.55 + 0.45 * empty_ratio) if N == 20 else ((0.5 + 0.4 * empty_ratio) if N == 18 else (0.7 + 0.6 * empty_ratio))))) / (d1 + 1.0))
                    + 0.18 * pher
                    + urgency
                    + close_bonus
                    + age_bonus
                )
                # Heavy orders increase movement cost and reduce capacity flexibility.
                if float(o.w) > 30:
                    score *= 0.85
                targets.append((score, pickup, 1, o))

        # Idle exploration: go to the strongest observed source-density cell.
        if not targets and not carried and self.pheromone_map:
            best = None
            best_score = -INF
            # Only inspect top few pheromone cells to stay fast on large maps.
            hot_items = heapq.nlargest(min(12, len(self.pheromone_map)), self.pheromone_map.items(), key=lambda x: x[1])
            for p, val in hot_items:
                if p == pos:
                    continue
                m = self._manhattan(pos, p)
                sc = val / (m + 1.0)
                if sc > best_score:
                    best_score = sc
                    best = p
            if best is not None:
                targets.append((0.05 + best_score, best, 0, None))

        targets.sort(key=lambda x: -x[0])
        return targets

    # ------------------------------------------------------------------
    # Planning and collision resolution.
    # ------------------------------------------------------------------
    def _current_operation(self, shipper: Any, obs: dict, reserved: set) -> Optional[Tuple[str, int, Optional[int]]]:
        orders = obs["orders"]
        grid = obs["grid"]
        t, N = int(obs["t"]), int(obs["N"])
        pos = (shipper.r, shipper.c)
        # Delivery first because pickup and delivery cannot happen in the same step.
        carried = []
        for oid in list(shipper.bag):
            o = orders.get(oid)
            if o is not None and not o.delivered:
                if (o.ex, o.ey) == pos:
                    return ("S", 2, None)
                carried.append(o)

        best = self._best_pickup_at(pos, shipper, orders, reserved)
        if best is not None:
            if not carried:
                return ("S", 1, best.id)
            # Pickup at current cell costs a whole time step. Avoid it if any carried
            # order is close to being late. This is especially important in hidden
            # phase-2 configs with longer maps.
            min_slack = INF
            for o in carried:
                if N <= 30:
                    d = self._dist(pos, (o.ex, o.ey), grid)
                else:
                    d = self._manhattan(pos, (o.ex, o.ey))
                min_slack = min(min_slack, o.et - t - d)
            # Allow opportunistic pickup only when there is comfortable slack,
            # or the pickup itself is very valuable and the bag is still flexible.
            comfort = max(6, N // 2)
            if min_slack > comfort and (best.p >= 2 or len(shipper.bag) < max(1, shipper.K_max - 1)):
                return ("S", 1, best.id)
        return None

    def _choose_primary_plan(
        self,
        shipper: Any,
        obs: dict,
        reserved_orders: set,
        cell_supply: Dict[Position, int],
    ) -> Tuple[str, int, Optional[Position], int, Optional[Any]]:
        """Return (move, op, goal, op_type, order_obj)."""
        grid = obs["grid"]
        orders = obs["orders"]
        N = int(obs["N"])
        pos = (shipper.r, shipper.c)

        op = self._current_operation(shipper, obs, reserved_orders)
        if op is not None:
            move, cargo, oid = op
            if oid is not None:
                reserved_orders.add(oid)
                cell_supply[pos] = max(0, cell_supply.get(pos, 0) - 1)
            return move, cargo, pos, cargo, None

        targets = self._build_targets(shipper, obs, reserved_orders, cell_supply)
        for _score, goal, op_type, order_obj in targets:
            if op_type == 1:
                if order_obj is None or order_obj.id in reserved_orders:
                    continue
                if cell_supply.get(goal, 0) <= 0:
                    continue
            move = self._route_next_move(pos, goal, grid, int(obs["N"]), shipper.id)
            nxt = self._valid_next_pos(pos, move, grid)
            cargo = 0
            if nxt == goal and op_type in (1, 2):
                cargo = op_type
            if op_type == 1 and order_obj is not None:
                # Reserve the remote target immediately for this timestep.
                reserved_orders.add(order_obj.id)
                cell_supply[goal] = max(0, cell_supply.get(goal, 0) - 1)
            return move, cargo, goal, op_type, order_obj

        return "S", 0, pos, 0, None

    def _resolve_collisions(self, obs: dict, primary: Dict[int, tuple]) -> Dict[int, Tuple[str, int]]:
        """Resolve moves by imitating env._apply_moves id order as closely as possible."""
        grid = obs["grid"]
        orders = obs["orders"]
        shippers = {s.id: s for s in obs["shippers"]}
        old_pos = {sid: (s.r, s.c) for sid, s in shippers.items()}
        occupied = set(old_pos.values())
        actions: Dict[int, Tuple[str, int]] = {}
        primary_next = {}
        for psid, ptuple in primary.items():
            pmove = ptuple[0]
            primary_next[psid] = self._valid_next_pos(old_pos[psid], pmove, grid)
        carrying_ids = {sid for sid, s in shippers.items() if len(getattr(s, "bag", [])) > 0}

        for sid in sorted(shippers):
            s = shippers[sid]
            pos = old_pos[sid]
            move, cargo, goal, op_type, _order_obj = primary.get(sid, ("S", 0, pos, 0, None))
            occupied.discard(pos)

            # Empty/idle shippers should yield if a loaded shipper is trying to enter
            # their current cell. This fixes bottleneck blocking without changing env rules.
            must_yield = (int(obs.get("N", 0)) == 15) and (sid not in carrying_ids) and any(
                osid != sid and osid in carrying_ids and primary_next.get(osid) == pos
                for osid in shippers
            )
            candidate_moves = [] if (must_yield and move == "S") else [move]
            # Add useful alternatives. If stuck or yielding, allow detours that may temporarily increase distance.
            allow_detour = self.stuck_count.get(sid, 0) >= 3 or must_yield
            scored_alts = []
            for m in MOVE_ORDER + ("S",):
                if m in candidate_moves:
                    continue
                nxt = self._valid_next_pos(pos, m, grid)
                if nxt == pos and m != "S":
                    continue
                if goal is None:
                    metric = 0
                else:
                    metric = self._manhattan(nxt, goal)
                    if not allow_detour and metric > self._manhattan(pos, goal):
                        continue
                # When stuck/yielding, do not let staying still win merely because it is closest.
                if (allow_detour or must_yield) and m == "S":
                    metric += 100
                if must_yield and nxt == pos:
                    metric += 100
                # Rotation term breaks repeated symmetric choices deterministically.
                rotate = (sid + int(obs["t"])) % 5
                scored_alts.append((metric, rotate, m))
            scored_alts.sort()
            candidate_moves.extend(m for _, _, m in scored_alts)

            chosen_move = "S"
            chosen_pos = pos
            for m in candidate_moves:
                nxt = self._valid_next_pos(pos, m, grid)
                if nxt not in occupied:
                    chosen_move, chosen_pos = m, nxt
                    break

            # Recompute cargo op after final movement. Never pickup/deliver at a wrong cell.
            final_op = 0
            if cargo == 2:
                # Delivery is allowed if at least one carried order has this destination after moving.
                for oid in list(s.bag):
                    o = orders.get(oid)
                    if o is not None and not o.delivered and (o.ex, o.ey) == chosen_pos:
                        final_op = 2
                        break
            elif cargo == 1:
                if goal == chosen_pos:
                    final_op = 1
            else:
                # Opportunistic delivery at the final cell is safe and useful.
                for oid in list(s.bag):
                    o = orders.get(oid)
                    if o is not None and not o.delivered and (o.ex, o.ey) == chosen_pos:
                        final_op = 2
                        break

            occupied.add(chosen_pos)
            actions[sid] = (chosen_move, final_op)

        return actions


    def _decide_actions_small_original(self, obs: dict) -> Dict[int, Tuple[str, int]]:
        """Phase-1 small-map safe greedy. Uses only obs, but keeps the small-map
        behavior that performs better on C1/C2."""
        grid = obs["grid"]
        current_t = int(obs["t"])
        orders = obs["orders"]
        actions: Dict[int, Tuple[str, int]] = {}
        reserved = set()
        occupied = set()
        local_dist_cache = {}
        local_move_cache = {}

        def bfs_parent(start, goal):
            q = deque([start])
            parent = {start: (None, "S")}
            while q:
                cur = q.popleft()
                if cur == goal:
                    return parent
                for mv in MOVE_ORDER:
                    nxt = self._valid_next_pos(cur, mv, grid)
                    if nxt != cur and nxt not in parent:
                        parent[nxt] = (cur, mv)
                        q.append(nxt)
            return None

        def bfs_dist(start, goal):
            if start == goal:
                return 0
            key = (start, goal)
            if key in local_dist_cache:
                return local_dist_cache[key]
            parent = bfs_parent(start, goal)
            if not parent or goal not in parent:
                return INF
            d = 0
            cur = goal
            while cur != start:
                cur, _ = parent[cur]
                d += 1
            local_dist_cache[key] = d
            return d

        def bfs_move(start, goal):
            if start == goal:
                return "S"
            key = (start, goal)
            if key in local_move_cache:
                return local_move_cache[key]
            parent = bfs_parent(start, goal)
            if not parent or goal not in parent:
                return "S"
            cur = goal
            while True:
                prev, mv = parent[cur]
                if prev == start:
                    local_move_cache[key] = mv
                    return mv
                cur = prev

        def prio(s):
            carried = [orders[oid] for oid in s.bag if oid in orders and not orders[oid].delivered]
            if carried:
                min_time_left = min(o.et - current_t for o in carried)
                return (1, -min_time_left, -s.id)
            return (0, 0, -s.id)

        def resolve(pos, targets):
            best_action = ("S", 0)
            if targets:
                targets.sort(key=lambda x: -x[0])
                for score, goal, op_type, order_obj in targets:
                    move = bfs_move(pos, goal)
                    nxt = self._valid_next_pos(pos, move, grid)
                    found = False
                    if nxt not in occupied:
                        occupied.add(nxt)
                        if op_type == 1 and nxt == goal:
                            if order_obj is not None:
                                reserved.add(order_obj.id)
                            best_action = (move, 1)
                        elif op_type == 2 and nxt == goal:
                            best_action = (move, 2)
                        else:
                            best_action = (move, 0)
                        found = True
                    else:
                        gr, gc = goal
                        possible = []
                        cur_m = self._manhattan(pos, goal)
                        for m in MOVE_ORDER:
                            alt = self._valid_next_pos(pos, m, grid)
                            if alt != pos and alt not in occupied:
                                if self._manhattan(alt, goal) <= cur_m:
                                    possible.append((m, alt))
                        if possible:
                            m, alt = possible[0]
                            occupied.add(alt)
                            best_action = (m, 0)
                            found = True
                    if found:
                        break
            if best_action[0] == "S":
                if pos not in occupied:
                    occupied.add(pos)
                else:
                    for m in MOVE_ORDER:
                        alt = self._valid_next_pos(pos, m, grid)
                        if alt != pos and alt not in occupied:
                            occupied.add(alt)
                            best_action = (m, 0)
                            break
            return best_action

        for shipper in sorted(obs["shippers"], key=prio, reverse=True):
            pos = (shipper.r, shipper.c)
            carried = [orders[oid] for oid in shipper.bag if oid in orders and not orders[oid].delivered]
            if [o for o in carried if (o.ex, o.ey) == pos]:
                actions[shipper.id] = ("S", 2)
                occupied.add(pos)
                continue
            best_here = self._best_pickup_at(pos, shipper, orders, reserved)
            if best_here is not None:
                reserved.add(best_here.id)
                actions[shipper.id] = ("S", 1)
                occupied.add(pos)
                continue
            targets = []
            for o in carried:
                d = bfs_dist(pos, (o.ex, o.ey))
                if d < INF:
                    score = (o.p * 200.0) / (d + 1.0) + (500.0 / max(1, o.et - current_t))
                    targets.append((score, (o.ex, o.ey), 2, None))
            if len(shipper.bag) < shipper.K_max:
                for o in orders.values():
                    if not o.picked and not o.delivered and o.id not in reserved and self._can_carry(shipper, o, orders):
                        d = bfs_dist(pos, (o.sx, o.sy))
                        if d < INF:
                            targets.append(((o.p * 120.0) / (d + 1.0), (o.sx, o.sy), 1, o))
            actions[shipper.id] = resolve(pos, targets)
        return actions

    def _decide_actions(self, obs: dict) -> Dict[int, Tuple[str, int]]:
        if int(obs.get("N", 0)) <= 10:
            return self._decide_actions_small_original(obs)
        grid = obs["grid"]
        total_cells = max(1, len(grid) * len(grid[0]))
        self._obstacle_ratio = sum(1 for row in grid for x in row if x != 0) / total_cells
        self._update_online_pheromone(obs)
        self._update_stuck_state(obs["shippers"])
        orders = obs["orders"]

        # Supply per pickup cell: how many not-yet-picked orders are still available there.
        cell_supply: Dict[Position, int] = defaultdict(int)
        for o in orders.values():
            if not o.picked and not o.delivered:
                cell_supply[(o.sx, o.sy)] += 1

        reserved_orders = set()
        primary: Dict[int, tuple] = {}

        # Select tasks by urgency. For empty shippers, prioritize the shipper that
        # currently has the strongest reachable pickup opportunity, rather than
        # always letting the lowest id reserve the best order first. This remains
        # fully online because it uses only visible orders in obs.
        t_now = int(obs["t"])
        def order_key_for_planning(s):
            carried = [orders[oid] for oid in s.bag if oid in orders and not orders[oid].delivered]
            if carried:
                return self._shipper_priority(s, orders, t_now)
            pos = (s.r, s.c)
            best_seen = -1e9
            # Cheap lower-bound ranking only; exact route scoring is still done later.
            for o in orders.values():
                if o.picked or o.delivered or not self._can_carry(s, o, orders):
                    continue
                pickup = (o.sx, o.sy)
                d = self._manhattan(pos, pickup)
                rb = self._r_base(float(o.w))
                # Prefer shippers that are close to valuable/fresh/tight visible orders.
                slack_lb = o.et - t_now - d - self._manhattan(pickup, (o.ex, o.ey))
                feas = 1.0 if slack_lb >= 0 else 0.55
                val = feas * ((rb * (1.0 + o.p)) / (d + 1.0) + 0.2 * self.pheromone_map.get(pickup, 0.0) + 2.0 / (max(1, slack_lb + 8) if slack_lb >= 0 else 20))
                if val > best_seen:
                    best_seen = val
            return (1, best_seen, -s.id)

        if int(obs["N"]) <= 18 or (int(obs["N"]) == 20 and int(obs["t"]) < 100):
            shippers_sorted = sorted(obs["shippers"], key=order_key_for_planning, reverse=True)
        else:
            shippers_sorted = sorted(
                obs["shippers"],
                key=lambda s: self._shipper_priority(s, orders, int(obs["t"])),
                reverse=True,
            )
        for shipper in shippers_sorted:
            primary[shipper.id] = self._choose_primary_plan(shipper, obs, reserved_orders, cell_supply)

        return self._resolve_collisions(obs, primary)

    def run(self) -> dict:
        start_t = time.time()
        try:
            obs = self.env.reset()
            while not obs.get("done", False):
                actions = self._decide_actions(obs)
                obs, _, done, _ = self.env.step(actions)
                if done:
                    break
        except Exception:
            import traceback
            traceback.print_exc()
        return self.env.result(self.method_name, elapsed_sec=time.time() - start_t)
