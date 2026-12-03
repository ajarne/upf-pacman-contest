"""Vanguard | AlexIsaac | UPF Pacman Capture the Flag.

Start at VanguardAgent.get_action: each stage receives one legal proposal
and either keeps it or replaces it. The two agents use the same policy and
share sightings and routes; neither has a permanent attack or defence role.

MovePolicy proposes a move using a hand-built score plus a learned correction.
The correction is a shared Double DQN trained offline on five-step returns
with experience replay (480 games against rule teams, the previous entrant
and frozen self-play policies). Training used changes in banked score, cargo
potential and a terminal win/loss bonus. Only inference runs in the contest.
Board stores BFS maze distances. RelayTour splits food between two couriers
and refines their routes to shorten the later homecoming. The tactical
stages handle stalls, interceptions, capsules, nearby enemies and the clock.
The final section is the frozen network data, not decision logic.
"""

import random
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from contest.game import Agent

NAMES = ("East", "West", "North", "South", "Stop")
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
DUEL_DEPTH = 3
MIN_INTERCEPT_CARGO = 3
CAPSULE_PROTECTION_VALUE = 0.85
OPENING_ROUTE_ATTEMPTS = 3
BANK_DETOUR_ALLOWANCE = 1


def create_team(first_index, second_index, is_red, **kwargs):
    """Contest entry point. Share information within this team, never across matches."""
    shared = TeamMemory()
    team = []
    for index in (first_index, second_index):
        agent = VanguardAgent(index)
        agent.navigator = MovePolicy(index)
        agent.navigator.shared = shared
        team.append(agent)
    return team


class VanguardAgent(Agent):
    """Contest-facing controller. Later tactical stages may override earlier proposals."""

    def get_action(self, state):
        move = self.navigator.propose_move(state)
        move = self.escape_if_stuck(state, move)
        move = self.intercept_carrier(state, move)
        move = self.support_or_bank(state, move)
        move = self.resolve_encounter(state, move)
        return self.bank_before_timeout(state, move)

    def register_initial_state(self, state):
        self.navigator.register_initial_state(state)
        self.red = state.is_on_red_team(self.index)
        self.board = self.navigator.board
        self.clock = 0
        self.last = None
        self.hist = deque(maxlen=20)
        self.pos = -1
        self.target = -1
        self.way = -1
        self.until = 0
        self.blocked = {}
        self.foes = {}
        self.recent_goal = -1

    def observation_function(self, state):
        return state.make_observation(self.index)

    def routes(self, start_cell, me, caps, anchor):
        """Dijkstra on danger-weighted cells; store the first move to each destination."""
        board = self.board
        d = board.distance
        cost = np.ones(board.cell_count)
        for cell, stamp, raider, scared in self.foes.values():
            age = self.clock - stamp
            if age > 32:
                continue
            effective = max(0, scared - age) if not raider else max(0, me.scared_timer)
            if raider and not effective:
                continue
            dist = d[cell].astype(float)
            area = board.home if raider else ~board.home
            discount = 1 / (1 + 0.037 * age)
            danger = np.maximum(0, 5.5 - np.maximum(dist, effective if not raider else 0))
            cost += (danger**1.8) * 0.78 * discount * area
        if len(caps):
            cost[caps] = 1.0
        if anchor >= 0:
            cost += np.maximum(0, 3.0 - d[anchor]) * 0.65
        # Find the nearest *safe* route and retain its first real movement.
        inf = 1e9
        route_cost = np.full(board.cell_count, inf)
        route_cost[start_cell] = 0.0
        actions = np.full(board.cell_count, 4, int)
        frontier = [(0.0, start_cell)]
        while frontier:
            distance_so_far, cell = heappop(frontier)
            if distance_so_far != route_cost[cell]:
                continue
            for j, neighbor in enumerate(board.next_cell[cell, :4]):
                neighbor = int(neighbor)
                candidate_cost = distance_so_far + cost[neighbor]
                if neighbor != cell and candidate_cost < route_cost[neighbor] - 1e-7:
                    route_cost[neighbor] = candidate_cost
                    actions[neighbor] = j if cell == start_cell else actions[cell]
                    heappush(frontier, (candidate_cost, neighbor))
        return route_cost, actions

    def escape_if_stuck(self, state, proposal):
        """If the courier repeats cells without progress, commit to an alternate route."""
        board = self.board
        d = board.distance
        i = self.index
        m = (i + 2) % 4
        me = state.get_agent_state(i)
        position = board.cell_id[state.get_agent_position(i)]
        mate_cell = board.cell_id[state.get_agent_position(m)]
        now = self.clock = self.clock + 1
        load = me.num_carrying
        cap = state.get_blue_capsules() if self.red else state.get_red_capsules()
        caps = np.array([board.cell_id[x] for x in cap], int)
        op = state.get_blue_team_indices() if self.red else state.get_red_team_indices()
        for j in op:
            e = state.get_agent_state(j)
            xy = state.get_agent_position(j)
            if xy is not None:
                self.foes[j] = (board.cell_id[xy], now, e.is_pacman, e.scared_timer)
            elif j in self.foes and e.is_pacman != self.foes[j][2]:
                del self.foes[j]
        current = (load, me.num_returned, len(caps))
        jump = self.pos >= 0 and d[position, self.pos] > 1
        self.pos = position
        if self.last != current or jump:
            self.hist.clear()
            self.target = -1
            self.way = -1
            self.until = 0
        self.last = current
        self.hist.append(position)
        if position == self.way:
            self.way = -1
        if position == self.target:
            self.target = -1
            self.hist.clear()
        if self.target >= 0 and now > self.until:
            self.blocked[self.target] = now
            self.target = -1
            self.way = -1
        if self.target < 0 and (now < self.until or len(self.hist) < 13):
            return proposal
        if self.target < 0:
            stuck = len(set(self.hist)) <= len(self.hist) * 0.62 and d[self.hist[0], position] <= 4
            if not stuck:
                return proposal
            # Do not abandon an intentional home block near a live carrier while ahead late.
            if (
                board.home[position]
                and state.data.timeleft < 170
                and state.get_score() * (1 if self.red else -1) > 0
                and any(state.get_agent_state(j).is_pacman for j in op)
            ):
                return proposal
        food = np.array(
            [
                board.cell_id[z]
                for z in (state.get_blue_food() if self.red else state.get_red_food()).as_list()
            ],
            int,
        )
        route_cost, actions = self.routes(
            position, me, caps, self.recent_goal if self.target >= 0 else self.navigator.goal
        )
        if self.target < 0:
            gate = board.home_gates
            away_gates = board.away_gates
            self.recent_goal = self.navigator.goal
            self.blocked = {z: n for z, n in self.blocked.items() if now - n < 68}
            if self.navigator.goal >= 0:
                self.blocked[self.navigator.goal] = now
            blocked = list(self.blocked)

            def avoid(z):
                return (
                    np.maximum(0, 8.0 - d[np.ix_(z, blocked)].min(1)) * 2.1
                    if blocked
                    else np.zeros(len(z))
                )

            mate_goal = self.navigator.shared.plan.get(m, (-1, -1, 0))[0]

            def choose(z, utility):
                if not len(z):
                    return -1
                return int(z[np.argmax(utility)])

            # Flank through a different gate before resuming the raid; pick another target than the teammate.
            t = np.r_[caps, food]
            best = -1
            way = -1
            value = -1e12
            if len(t):
                for k, y in enumerate(away_gates):
                    stretch = np.maximum(0, route_cost[y] - d[position, y])
                    dg = d[y, t]
                    v = (
                        5 * (np.arange(len(t)) < len(caps))
                        - 0.6 * dg
                        - 0.9 * route_cost[y]
                        - 0.8 * stretch
                        - avoid(t)
                    )
                    v -= 3 * (mate_goal >= 0) * (d[t, max(0, mate_goal)] <= 5)
                    v += 0.7 * np.minimum(14, d[position, y])
                    v -= 3 * (d[y, t] > 14)
                    h = int(v.argmax())
                    if v[h] > value:
                        best = int(t[h])
                        way = int(y)
                        value = v[h]
            capgoal = choose(
                caps,
                -0.65 * route_cost[caps]
                - avoid(caps)
                + (1.3 * np.minimum(12, d[mate_cell, caps]) if len(caps) else 0),
            )
            harvest = choose(
                food, -route_cost[food] - avoid(food) + 0.55 * np.minimum(12, d[mate_cell, food])
            )
            return_gate = choose(gate, -route_cost[gate] - avoid(gate) * 0.3)
            clear = return_gate if load else harvest
            targets = [(-1, -1), (best, way), (capgoal, -1), (clear, -1)]
            mask = np.array([True, best >= 0, capgoal >= 0, clear >= 0])
            prior = np.array([-0.42, 0.21, 0.11, 0.30 if load >= 2 else -0.03], np.float32)
            prior[~mask] = -1e8
            k = int(np.argmax(prior))
            self.target, self.way = targets[k]
            self.until = now + (
                8 if k == 0 else min(36, max(14, int(d[position, self.target]) + 9))
            )
            if k == 0:
                return proposal
            if self.way == position:
                self.way = -1
        z = self.way if self.way >= 0 else self.target
        if z == position:
            return proposal
        self.navigator.goal = self.target
        self.navigator.kind = (
            2 if self.target in board.home_gates else 1 if self.target in caps else 0
        )
        self.navigator.shared.plan[i] = (
            self.navigator.goal,
            self.navigator.kind,
            -state.data.timeleft,
        )
        return NAMES[int(actions[z])]

    def intercept_carrier(self, state, base):
        """Block a carrier only if we can reach its exit in time."""
        player, board, i = self.navigator, self.board, self.index
        d = board.distance
        p = board.cell_id[state.get_agent_position(i)]
        m = (i + 2) % 4
        me, mate = state.get_agent_state(i), state.get_agent_state(m)
        mate_cell = board.cell_id[state.get_agent_position(m)]
        load, now = me.num_carrying, -state.data.timeleft
        foes = [(j, state.get_agent_state(j)) for j in ((i + 1) % 4, (i + 3) % 4)]
        seen = player.shared.sight
        legal = [a for a in range(5) if NAMES[a] in state.get_legal_actions(i)]
        neighbors = board.next_cell[p]
        if not me.scared_timer and (board.home[p] or (not load and board.distance_home[p] <= 4)):
            defended = [
                board.cell_id[z]
                for z in (state.get_red_capsules() if self.red else state.get_blue_capsules())
            ]
            options = []
            for j, e in foes:
                if not e.is_pacman:
                    continue
                xy = state.get_agent_position(j)
                if xy is not None:
                    z, age = board.cell_id[xy], 0
                elif j in seen and seen[j][2] and now - seen[j][1] <= 12:
                    z, age = seen[j][0], (now - seen[j][1]) / 4
                else:
                    bites = [(t, z) for z, t in player.shared.bites.items() if now - t <= 8]
                    if not bites:
                        continue
                    t, z = max(bites)
                    age = (now - t) / 4 + 1
                if xy is not None and d[p, z] == 1 and board.home[z]:
                    return NAMES[next(a for a in legal if neighbors[a] == z)]
                cargo = e.num_carrying
                if (
                    cargo < MIN_INTERCEPT_CARGO
                    or d[p, z] > 16
                    or (
                        board.home[mate_cell]
                        and not mate.scared_timer
                        and d[mate_cell, z] + 2 < d[p, z]
                    )
                ):
                    continue
                # Race to a cut-off along likely return routes. A faster rival capsule invalidates a distant ambush.
                wall = int(board.dead_end_exit[z])
                goals = [
                    (int(g), float(d[z, g] - board.distance_home[z]))
                    for g in board.home_gates
                    if d[z, g] <= board.distance_home[z] + 3
                ]
                if board.dead_end_depth[z] > 0:
                    goals.append((wall, -4.0))
                for g, pen in goals:
                    if not board.home[g] or d[p, g] > d[z, g] + 1 - age or d[p, g] > 11:
                        continue
                    if any(d[z, c] + 2 < d[p, g] for c in defended):
                        continue
                    # Move toward the carrier if that also seals the way out.
                    target = z if xy is not None and d[p, z] + d[p, g] <= d[z, g] + 1 else g
                    options.append(
                        (cargo - 0.7 * d[p, g] - 0.4 * d[p, z] - 1.5 * pen - age, target, z)
                    )
            if options:
                v, t, z = max(options)
                if v >= 0:
                    a = min(
                        legal,
                        key=lambda a: (
                            not board.home[neighbors[a]],
                            d[neighbors[a], t],
                            d[neighbors[a], z] if t != p else 0,
                            NAMES[a] != base,
                        ),
                    )
                    return NAMES[a]
        return base

    def support_or_bank(self, state, proposal):
        """Take a capsule for a threatened courier or bank via an inexpensive detour."""
        board = self.board
        i = self.index
        j = (i + 2) % 4
        d = board.distance
        me = state.get_agent_state(i)
        mate = state.get_agent_state(j)
        sh = self.navigator.shared
        p = board.cell_id[state.get_agent_position(i)]
        m = board.cell_id[state.get_agent_position(j)]
        legal = [a for a in range(5) if NAMES[a] in state.get_legal_actions(i)]
        neighbors = board.next_cell[p]
        base = NAMES.index(proposal)
        if not board.home[p] and me.num_carrying:
            num = me.num_carrying
        else:
            num = 0
            self.bank_target = -1
        foes = [(f, state.get_agent_state(f)) for f in ((i + 1) % 4, (i + 3) % 4)]
        caps = [
            board.cell_id[z]
            for z in (state.get_blue_capsules() if self.red else state.get_red_capsules())
        ]
        food = state.get_blue_food() if self.red else state.get_red_food()
        now = -state.data.timeleft
        seen = [
            (z, v.scared_timer, (now - t) / 4)
            for f, v in foes
            if not v.is_pacman and f in sh.sight
            for z, t, raid in [sh.sight[f]]
            if not raid and now - t <= 36
        ]

        def threat(z):
            return min([max(d[k, z], t) + age * 0.7 for k, t, age in seen] + [100])

        if caps:
            for ally, pos in [(mate, m), (me, p)]:
                if not ally.is_pacman:
                    continue
                under = threat(pos)
                if under > 5 + min(4, ally.num_carrying / 2):
                    continue
                c = min(caps, key=lambda z: d[p, z])
                if d[p, c] <= min(9, 3 + ally.num_carrying) and (pos != m or d[p, c] + 1 < d[m, c]):
                    safe = [
                        a
                        for a in legal
                        if neighbors[a] == c
                        or board.home[neighbors[a]]
                        or threat(neighbors[a]) > 1.01
                    ]
                    if safe and d[p, c] > 0:
                        a = min(safe, key=lambda a: (d[neighbors[a], c], NAMES[a] != proposal))
                        if d[neighbors[a], c] < d[p, c]:
                            return NAMES[a]
        if not num:
            return proposal
        heat = threat(p)
        g = getattr(self, "bank_target", -1)
        if g >= 0 and (board.distance_home[p] > d[p, g] or (d[p, g] > 3 and heat < 4)):
            g = self.bank_target = -1
        if g >= 0 or (num >= 3 and board.distance_home[p] <= 6):
            raw = [
                z
                for z in sh.tours.last_plan.get(i, [])
                if food[board.coordinates[z][0]][board.coordinates[z][1]]
            ]
            t = raw[0] if raw else -1
            if g < 0 and t >= 0:
                dt = d[p, board.home_gates] + d[board.home_gates, t] - d[p, t]
                fee = np.array(
                    [
                        max(0.0, 2 + d[p, h] - threat(int(h))) * 2 if seen else 0
                        for h in board.home_gates
                    ]
                )
                ix = int(np.argmin(dt + 0.2 * d[p, board.home_gates] + fee))
                limit = (
                    BANK_DETOUR_ALLOWANCE
                    + min(5, num // 3)
                    + 2 * (heat < 9)
                    - 2 * (all(v.is_pacman for _, v in foes))
                )
                if dt[ix] + fee[ix] <= limit and d[p, board.home_gates[ix]] <= max(2, num // 2):
                    g = self.bank_target = int(board.home_gates[ix])
            if g >= 0:
                safe = [
                    a
                    for a in legal
                    if board.home[neighbors[a]]
                    or neighbors[a] in caps
                    or threat(neighbors[a]) > 1.01
                ]
                if safe:
                    a = min(
                        safe,
                        key=lambda a: (
                            d[neighbors[a], g],
                            -min(5.0, threat(neighbors[a])),
                            a != base,
                        ),
                    )
                    if d[neighbors[a], g] < d[p, g]:
                        return NAMES[a]
        return proposal

    def resolve_encounter(self, state, proposal):
        """Look ahead against the nearest visible rival. Opponent nodes weight the worst reply 94%."""
        board = self.board
        i = self.index
        p = board.cell_id[state.get_agent_position(i)]
        me = state.get_agent_state(i)
        foes = []
        for j in ((i + 1) % 4, (i + 3) % 4):
            xy = state.get_agent_position(j)
            if xy is not None:
                v = board.cell_id[xy]
                foes.append((int(board.distance[p, v]), j, v, state.get_agent_state(j)))
        if not foes:
            return proposal
        dist, j, v, enemy = min(foes, key=lambda e: e[:2])
        if dist > 2 * DUEL_DEPTH + 1:
            return proposal
        if not hasattr(board, "moves"):
            board.moves = [
                tuple(dict.fromkeys(int(n) for n in row if n != z)) + (z,)
                for z, row in enumerate(board.next_cell)
            ]
        cap = {
            board.cell_id[z]
            for z in (state.get_blue_capsules() if self.red else state.get_red_capsules())
        }
        dc = {
            board.cell_id[z]
            for z in (state.get_red_capsules() if self.red else state.get_blue_capsules())
        }
        load = me.num_carrying
        enemy_cargo = enemy.num_carrying
        a0 = NAMES.index(proposal)
        base = int(board.next_cell[p, a0])
        legal = {int(board.next_cell[p, k]): k for k in range(4) if board.next_cell[p, k] != p}
        legal[p] = 4

        def dangerous(z):
            if z in cap:
                return 0
            if board.home[z]:
                return int(
                    any(
                        (z == h or board.distance[z, h] == 1)
                        and (me.scared_timer > 1 or (z in dc and z != h))
                        for _, _, h, o in foes
                    )
                )
            return int(
                any(
                    (z == h or board.distance[z, h] == 1) and o.scared_timer == 0
                    for _, _, h, o in foes
                )
            )

        risks = {z: dangerous(z) for z in legal}
        # Captures on our turn precede the reply; an unscared defender can take a
        # once-frightened pursuer after it crosses only when the roles really allow it.
        for _, _, h, o in foes:
            can_capture = h in legal and (
                (board.home[h] and me.scared_timer == 0)
                or (not board.home[h] and (o.scared_timer > 0 or h in cap))
            )
            if can_capture and not any(
                w != h and board.distance[w, h] <= 1 and not board.home[h] and e.scared_timer == 0
                for _, _, w, e in foes
            ):
                return NAMES[legal[h]]
        if base in cap and not risks[base]:
            return proposal
        if dist > DUEL_DEPTH + 2 and not risks[base]:
            return proposal
        if (
            me.scared_timer > DUEL_DEPTH + 2
            and enemy.scared_timer > DUEL_DEPTH + 2
            and not risks[base]
        ):
            return proposal
        home = board.home
        distance = board.distance
        moves = board.moves
        goal = self.navigator.goal
        if goal < 0 or (goal == p and base != p):
            goal = base
        # The long-range route remains the tie-break; this search is deliberately
        # small, local, and never needs the other team's hidden position.
        owncost = 34 + min(28, 2.4 * load)
        theirvalue = 26 + min(30, 2.5 * enemy_cargo)

        @lru_cache(None)
        def value(own_cell, enemy_cell, turn, depth, own_scared, enemy_scared):
            if depth == 0:
                proximity = max(0, 4 - int(distance[own_cell, enemy_cell]))
                chase = proximity * (
                    1.3
                    if home[own_cell] and home[enemy_cell] and own_scared == 0
                    else -0.8
                    if not home[own_cell] and enemy_scared == 0
                    else 0
                )
                return (
                    -min(9, int(distance[own_cell, goal]) - int(distance[p, goal])) * 0.87 + chase
                )
            if turn == 0:
                best = -1e4
                for z in moves[own_cell]:
                    if z in cap:
                        score = 10.0 + 0.5 * load - 0.3 * distance[z, goal]
                    elif z == enemy_cell:
                        score = (
                            theirvalue
                            if (home[z] and own_scared == 0) or (not home[z] and enemy_scared > 0)
                            else -owncost
                        )
                    else:
                        score = 0.94 * value(
                            z, enemy_cell, 1, depth, max(own_scared - 1, 0), enemy_scared
                        )
                        if home[z] and not home[own_cell] and depth == DUEL_DEPTH:
                            score += min(7, load * 0.65)
                    best = max(best, score)
                return best
            values = []
            for z in moves[enemy_cell]:
                if z in dc:
                    score = -9.0 - 0.3 * enemy_cargo
                elif z == own_cell:
                    score = (
                        -owncost
                        if (home[own_cell] and own_scared > 0)
                        or (not home[own_cell] and enemy_scared == 0)
                        else theirvalue
                    )
                else:
                    score = value(own_cell, z, 0, depth - 1, own_scared, max(enemy_scared - 1, 0))
                    if not home[z] and home[enemy_cell] and depth == DUEL_DEPTH:
                        score -= min(7, enemy_cargo * 0.65)
                values.append(score)
            return 0.94 * min(values) + 0.06 * sum(values) / len(values)

        ranked = []
        for z in legal:
            vs = value(z, v, 1, DUEL_DEPTH, max(0, me.scared_timer - 1), enemy.scared_timer)
            if board.home[z] and not board.home[p]:
                vs += min(7, load * 0.65)
            if z in cap:
                vs = 16 + load
            rank = vs + 2.6 * (z == base) - 0.6 * (z == p) - int(risks[z]) * 90
            ranked.append((rank, z))
        _, z = max(ranked, key=lambda a: (a[0], a[1] == base, -a[1]))
        return NAMES[legal[z]]

    def bank_before_timeout(self, state, proposal):
        """Prefer a safe crossing if there may not be time for another trip."""
        board = self.board
        i = self.index
        me = state.get_agent_state(i)
        load = me.num_carrying
        position = board.cell_id[state.get_agent_position(i)]
        op = ((i + 1) % 4, (i + 3) % 4)
        en = [state.get_agent_state(j) for j in op]
        remaining = state.data.timeleft / 4
        d = board.distance
        sh = self.navigator.shared
        score_lead = state.get_score() * (1 if self.red else -1)
        neighbors = board.next_cell[position]
        legal = [a for a in range(5) if NAMES[a] in state.get_legal_actions(i)]
        # Only use a real clock for a score-preserving return; an enemy that reaches
        # the food-to-win threshold ends the game, regardless of a temporary lead.
        if board.home[position]:
            self.closing = False
        elif load and remaining <= board.distance_home[position] + min(
            30, 8 + load + max(0, load + score_lead) * 0.5
        ):
            self.closing = True
        if load and getattr(self, "closing", False):
            caps = {
                board.cell_id[z]
                for z in (state.get_blue_capsules() if self.red else state.get_red_capsules())
            }
            enemy_arrival = np.full(board.cell_count, 100.0)
            for k, e in zip(op, en):
                if k not in sh.sight:
                    continue
                z, stamp, raid = sh.sight[k]
                age = (-state.data.timeleft - stamp) / 4
                if age > 6 or (raid and board.distance_home[z] > 2):
                    continue
                enemy_arrival = np.minimum(
                    enemy_arrival, np.maximum(e.scared_timer, d[z]) + age * 0.65
                )
            # Reuse the safest border interception point across ties.
            return_gate = int(
                board.home_gates[
                    np.argmin(
                        d[position, board.home_gates]
                        + 3 * np.maximum(0, 4 - enemy_arrival[board.away_gates])
                    )
                ]
            )
            if (
                neighbors[NAMES.index(proposal)] in caps
                or board.home[neighbors[NAMES.index(proposal)]]
            ):
                return proposal
            actions = [
                a
                for a in legal
                if board.home[neighbors[a]]
                or neighbors[a] in caps
                or enemy_arrival[neighbors[a]] > 1
            ]
            if actions:
                a = min(
                    actions,
                    key=lambda a: (
                        d[neighbors[a], return_gate]
                        + 2 * max(0, 3.0 - enemy_arrival[neighbors[a]]),
                        NAMES[a] != proposal,
                    ),
                )
                if d[neighbors[a], return_gate] < d[position, return_gate]:
                    return NAMES[a]
        return proposal


def unit(x):
    return max(0.0, min(1.0, float(x)))


class Board:
    """Number the walkable cells, then cache BFS distances, border gates and dead-end mouths."""

    def __init__(self, s, red):
        xy = self.coordinates = sorted(s.get_walls().as_list(False))
        idx = self.cell_id = {p: i for i, p in enumerate(xy)}
        n = len(xy)
        self.cell_count = n
        self.y = np.array([p[1] for p in xy])
        self.width = s.get_walls().width
        self.home = np.array([(x < self.width // 2) == red for x, y in xy])
        self.next_cell = nb = np.array(
            [[idx.get((x + a, y + b), i) for a, b in STEPS] for i, (x, y) in enumerate(xy)]
        )
        self.home_gates = np.flatnonzero(self.home & ~self.home[nb[:, 0 if red else 1]])
        self.away_gates = nb[self.home_gates, 0 if red else 1]
        adj = [set(map(int, r[:4])) - {i} for i, r in enumerate(nb)]
        self.distance = d = np.full((n, n), 500, dtype=np.int16)
        for i in range(n):
            q = deque([i])
            row = d[i]
            row[i] = 0
            while q:
                a = q.popleft()
                v = int(row[a]) + 1
                for j in adj[a]:
                    if row[j] == 500:
                        row[j] = v
                        q.append(j)
        self.distance_home = d[:, self.home_gates].min(1)
        degree = [len(ns) for ns in adj]
        q = deque(i for i, v in enumerate(degree) if v == 1)
        chain = []
        while q:
            i = q.popleft()
            ex = [j for j in adj[i] if degree[j]]
            if ex:
                j = ex[0]
                chain.append((i, j))
                degree[i] = 0
                degree[j] -= 1
                if degree[j] == 1:
                    q.append(j)
        mouth = np.arange(n)
        for i, j in reversed(chain):
            mouth[i] = mouth[j]
        self.dead_end_exit = mouth
        self.dead_end_depth = d[np.arange(n), mouth]
        self.initial = (s.get_blue_food() if red else s.get_red_food()).count()
        self.spawns = {i: idx[s.get_initial_agent_position(i)] for i in range(4)}


class Tour:
    """Two open collection routes cut from a 2-opt cycle. Assignment minimizes the later homecoming."""

    def __init__(self):
        self.cycle = []
        self.since = -99999
        self.last_plan = {}
        self.frozen = set()

    def setup(self, b, food):
        f = list(map(int, food))
        fs = set(f)
        d = b.distance
        if fs <= self.frozen and len(self.cycle):
            self.cycle = [z for z in self.cycle if z in fs]
        else:
            starts = [f[0], f[-1], min(f, key=lambda z: b.distance_home[z])]
            best = None
            cost = 1e9
            for start in starts:
                pool = set(f)
                pool.remove(start)
                order = [start]
                while pool:
                    p = order[-1]
                    q = min(pool, key=lambda z: (d[p, z], z))
                    order.append(q)
                    pool.remove(q)
                for _ in range(10):
                    a = np.array(order)
                    c = np.roll(a, -1)
                    gain = d[a, c][:, None] + d[a, c] - d[np.ix_(a, a)] - d[np.ix_(c, c)]
                    gain = np.triu(gain, 2)
                    jj = np.unravel_index(gain.argmax(), gain.shape)
                    if gain[jj] <= 0:
                        break
                    k, j = jj
                    order[k + 1 : j + 1] = reversed(order[k + 1 : j + 1])
                v = sum(int(d[z, y]) for z, y in zip(order, order[1:] + order[:1]))
                if v < cost:
                    cost = v
                    best = order
            self.cycle = best
        self.frozen = fs

    def plan(self, b, f, p, m, i, now, need, threat, cfg):
        saved = self.last_plan
        ids = (i, (i + 2) % 4)
        fs = set(map(int, f))
        new = not fs <= self.frozen
        # Eating the next waypoint removes it immediately, without a global role flip.
        if not new and now - self.since < cfg.get("horizon", 32) and all(j in saved for j in ids):
            rs = [[z for z in saved[j] if z in fs] for j in ids]
            if sum(map(len, rs)) >= min(len(fs), max(1, need)):
                return rs
        self.setup(b, f)
        d = b.distance
        cy = list(self.cycle)
        k = len(cy)
        # Only surplus food may be omitted. Prefer outliers costly to visit and exit.
        spare = min(2, max(0, k - max(1, need)))
        for _ in range(spare):
            if len(cy) < 4:
                break
            a = np.array(cy)
            prev = np.roll(a, 1)
            nx = np.roll(a, -1)
            save = d[prev, a] + d[a, nx] - d[prev, nx]
            pts = (
                save
                + 0.26 * b.dead_end_depth[a]
                + 0.07 * np.minimum(d[p, a], d[m, a])
                - 0.95 * (np.minimum(d[p, a], d[m, a]) < 3)
            )
            cy.pop(int(pts.argmax()))
        k = len(cy)
        if k == 1:
            r = [[cy[0]], []] if d[p, cy[0]] <= d[m, cy[0]] else [[], [cy[0]]]
        else:
            a = np.array(cy)
            ar = np.r_[a, a]
            pair = d[ar[:-1], ar[1:]]
            acc = np.r_[0, np.cumsum(pair)]
            u = np.arange(k)[:, None]
            size = np.arange(1, k)[None, :]
            v = u + size - 1
            end = u + k - 1
            a0 = ar[u]
            a1 = ar[v]
            b0 = ar[v + 1]
            b1 = ar[end]
            la = acc[v] - acc[u]
            lb = acc[end] - acc[v + 1]

            def side(start, first, last, actor):
                attach = d[start, first]
                home = b.distance_home[last]
                old = saved.get(actor, [])
                stick = np.isin(first, old[:2]) if old else 0
                return attach + home - 0.9 * stick

            cf = side(p, a0, a1, i)
            cr = side(p, a1, a0, i)
            mf = side(m, b0, b1, ids[1])
            mr = side(m, b1, b0, ids[1])
            ca = la + np.minimum(cf, cr)
            cb = lb + np.minimum(mf, mr)
            val = np.maximum(ca, cb) + 0.32 * (ca + cb)
            row, col = np.unravel_index(val.argmin(), val.shape)
            split = col + 1
            order = (cy + cy)[row : row + k]
            ra, rb = order[:split], order[split:]
            if cr[row, col] < cf[row, col]:
                ra.reverse()
            if mr[row, col] < mf[row, col]:
                rb.reverse()
            r = [ra, rb]
        self.last_plan = dict(zip(ids, r))
        self.since = now
        return r


class RelayTour(Tour):
    """Minimize the later of two food deliveries. Search visits, split, orientation and surplus dots jointly."""

    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(321767)
        self.neigh = {}
        self.initialized = False

    def neighbors(self, n):
        if n not in self.neigh:
            seq = list(range(n))
            ops = [seq]
            for i in range(n):
                for j in range(i + 1, n):
                    ops.append(seq[:i] + seq[i : j + 1][::-1] + seq[j + 1 :])
                    u = seq.copy()
                    u[i], u[j] = u[j], u[i]
                    ops.append(u)
                    for a, c in [(i, j), (j, i)]:
                        u = seq.copy()
                        v = u.pop(a)
                        u.insert(c, v)
                        ops.append(u)
                    if i + 1 < j:
                        u = seq.copy()
                        v = u[i : i + 2]
                        del u[i : i + 2]
                        u[j - 1 : j - 1] = v
                        ops.append(u)
            self.neigh[n] = np.asarray(ops, dtype=np.int16)
        return self.neigh[n]

    def initial_split(self, board, start, order, needed, previous, opening, cfg):
        distance = board.distance
        near = board.distance_home
        u, v = start
        size = len(order)
        rng = self.rng

        def split(rows, full=False):
            a = rows[:, :needed]
            first = a[:, 0, None]
            last = a[:, -1, None]
            acc = np.concatenate(
                (
                    np.zeros((len(a), 1), np.int32),
                    np.cumsum(distance[a[:, :-1], a[:, 1:]], axis=1, dtype=np.int32),
                ),
                axis=1,
            )
            lf = distance[u, first] + near[a]
            lr = distance[u, a] + near[first]
            rf = distance[v, a] + near[last]
            rr = distance[v, last] + near[a]
            first_length = np.pad(acc + np.minimum(lf, lr), ((0, 0), (1, 0)))
            second_length = np.pad(acc[:, -1, None] - acc + np.minimum(rf, rr), ((0, 0), (0, 1)))
            result = np.maximum(first_length, second_length) + 0.075 * (
                first_length + second_length
            )
            if not full:
                return result.min(1)
            j = int(result[0].argmin())
            ar = a[0]
            x = ar[:j].tolist()
            y = ar[j:].tolist()
            if j and lr[0, j - 1] < lf[0, j - 1]:
                x.reverse()
            if j < needed and rr[0, j] < rf[0, j]:
                y.reverse()
            return [x, y]

        pool = self.neighbors(size)
        order = list(map(int, order))
        s = set(order)
        warm = [z for z in previous if z in s]
        warm += sorted(s - set(warm))
        candidates = [warm, order]
        for pivot in [u, v, order[0], order[-1]]:
            rem = set(order)
            seq = []
            p = pivot
            while rem:
                z = min(rem, key=lambda z: (distance[p, z], z))
                seq.append(z)
                rem.remove(z)
                p = z
            candidates.append(seq)
        # Mixed starts and a best-so-far record escape local minima without increasing move latency.
        for _ in range(4):
            off = int(rng.integers(size))
            candidates.append(order[off:] + order[:off])
        roots = np.asarray(candidates, int)
        ev = split(roots)
        best = roots[int(ev.argmin())].copy()
        cost = ev.min()
        cur = best.copy()
        rounds, batch = (
            (cfg.get("opening_rounds", 68), 152) if opening else (cfg.get("road_rounds", 12), 88)
        )
        for j in range(rounds):
            cand = cur[pool[rng.integers(len(pool), size=min(len(pool), batch))]]
            ev = split(cand)
            i = int(ev.argmin())
            old = split(cur[None, :])[0]
            if ev[i] < old:
                cur = cand[i].copy()
                if ev[i] < cost:
                    cost = ev[i]
                    best = cur.copy()
            else:
                cur = (roots[int(rng.integers(len(roots)))] if j % 11 == 0 else best).copy()
                for q in range(1 + j % 3):
                    cur = cur[pool[int(rng.integers(len(pool)))]]
        return split(best[None, :], True)

    def solve(self, board, start, order, needed, previous, opening, cfg):
        """Improve the split with swaps, reversals and transfers, including which surplus dots to skip."""
        paths = self.initial_split(board, start, order, needed, previous, opening, cfg)
        n = len(order)
        if n < 4 or n > 38:
            return paths
        mat = board.distance[np.ix_(order, order)]
        ix = {z: i for i, z in enumerate(order)}
        a0, a1 = ([ix[z] for z in route] for route in paths)
        extra = sorted(set(range(n)) - set(a0) - set(a1))
        sequence = np.array(a0 + [n] + a1 + extra, dtype=np.int16)
        if not hasattr(self, "edits"):
            self.edits = {}
        if n not in self.edits:
            ident = list(range(n + 1))
            moves = {tuple(ident)}
            for i in range(n + 1):
                for j in range(i + 1, n + 1):
                    a = ident.copy()
                    a[i], a[j] = a[j], a[i]
                    moves.add(tuple(a))
                    moves.add(tuple(ident[:i] + ident[i : j + 1][::-1] + ident[j + 1 :]))
                    for x, y in ((i, j), (j, i)):
                        for length in (1, 2):
                            if x + length > n + 1:
                                continue
                            a = ident.copy()
                            part = a[x : x + length]
                            del a[x : x + length]
                            a[y:y] = part
                            moves.add(tuple(a))
            self.edits[n] = np.array(sorted(moves), dtype=np.int16)
        moves = self.edits[n]
        arc = np.zeros((n + 1, n + 1), np.int16)
        arc[:n, :n] = mat
        arc[:n, n] = board.distance_home[order]
        arc[n, :n] = board.distance[start[1], order]
        front = np.r_[board.distance[start[0], order], 0]
        back = np.r_[board.distance_home[order], 0]

        def objective(rows):
            t = rows[:, : needed + 1]
            sep = t == n
            pos = sep.argmax(1)
            ri = np.arange(len(t))
            acc = np.zeros((len(t), needed + 1), np.int32)
            np.cumsum(arc[t[:, :-1], t[:, 1:]], axis=1, out=acc[:, 1:])
            one = front[t[:, 0]] + acc[ri, pos]
            two = acc[:, -1] - acc[ri, pos] + back[t[:, -1]]
            return np.maximum(one, two) * 32 + one + two + 200000 * (~sep.any(1))

        best = sequence.copy()
        best_cost = int(objective(best[None, :])[0])
        cur = best.copy()
        current_cost = best_cost
        for j in range(46 if opening else 5):
            rows = cur[moves]
            v = objective(rows)
            z = int(v.argmin())
            if v[z] < current_cost:
                cur = rows[z]
                current_cost = int(v[z])
                if current_cost < best_cost:
                    best = cur.copy()
                    best_cost = current_cost
            else:
                cur = best.copy()
                for _ in range(2 + j % 3):
                    cur = cur[moves[int(self.rng.integers(len(moves)))]]
                if n not in cur[: needed + 1]:
                    cur = best.copy()
                current_cost = int(objective(cur[None, :])[0])
        raw = best[: needed + 1].tolist()
        j = raw.index(n)
        return [[order[x] for x in part] for part in (raw[:j], raw[j + 1 :])]

    def plan(self, b, f, p, m, i, now, need, threat, cfg):
        ids = (i, (i + 2) % 4)
        s = set(map(int, f))
        k = min(len(s), max(0, int(np.ceil(need))))
        if not k:
            self.last_plan = {j: [] for j in ids}
            self.frozen = s
            return [[], []]
        old = [[z for z in self.last_plan.get(j, []) if z in s] for j in ids]
        if s <= self.frozen and sum(map(len, old)) == k and now - self.since < cfg.get("span", 100):
            return old
        self.setup(b, f)
        if len(s) > 54:
            return super().plan(b, f, p, m, i, now, need, threat, cfg)
        order = self.solve(b, [p, m], self.cycle, k, old[0] + old[1], not self.initialized, cfg)
        self.initialized = True
        self.last_plan = dict(zip(ids, order))
        self.since = now
        return order


class TeamMemory:
    """Per-team sightings, missing food, teammate intentions and current food routes."""

    def __init__(self):
        self.board = None
        self.registered = set()
        self.sight = {}
        self.plan = {}
        self.bites = {}
        self.food = None
        self.tours = RelayTour()


class MovePolicy(Agent):
    """Score five actions from public observations, then follow the joint route when safe."""

    def propose_move(self, state):
        features, legal_mask, intentions, targets = self.encode(state)
        scores = features[:, 0].copy()
        w1, bias1, w2, bias2, w3, bias3 = self.model
        hidden = np.maximum(0, features @ w1 + bias1)
        hidden = np.maximum(0, hidden @ w2 + bias2)
        scores += 0.4 * ((hidden @ w3).ravel() + bias3[0])
        legal = np.flatnonzero(legal_mask)
        jitter = np.array([self.rng.random() * 0.035 for _ in legal])
        action = int(legal[np.argmax(scores[legal] + jitter)])
        self.goal, self.kind = int(targets[action]), int(intentions[action])
        self.shared.plan[self.index] = (self.goal, self.kind, -state.data.timeleft)
        return self.relay_move(state, NAMES[action])

    def register_initial_state(self, state):
        from contest import capture

        self.win_count = (
            state.get_blue_food().count() + state.get_red_food().count() + 1
        ) // 2 - capture.MIN_FOOD
        shared = self.shared
        if self.index in shared.registered:
            shared.__init__()
        shared.registered.add(self.index)
        self.red = state.is_on_red_team(self.index)
        if shared.board is None:
            shared.board = Board(state, self.red)
        self.board = shared.board
        self.rng = random.Random(getattr(self, "seed", 71335) + self.index * 923)
        self.cfg = getattr(
            self,
            "cfg",
            {
                "tour": 24.0,
                "caps": 14.0,
                "bankbase": -14.0,
                "chase": 7.0,
                "capslack": 6,
                "danger": 8,
                "span": 64,
            },
        )
        self.visit = deque(maxlen=16)
        self.goal = -1
        self.kind = -1
        self.prev = -1
        self.model = NETWORK_WEIGHTS
        self.plan_opening_routes(state)

    def plan_opening_routes(self, state):
        shared = self.shared
        board = self.board
        if getattr(shared, "warm", False):
            return
        f = state.get_blue_food() if self.red else state.get_red_food()
        food = [board.cell_id[z] for z in f.as_list()]
        ids = sorted((self.index, (self.index + 2) % 4))
        if not 4 <= len(food) <= 38:
            return
        pos = [board.spawns[k] for k in ids]
        tour = shared.tours
        best = None
        best_cost = float("inf")
        needed = min(self.win_count, len(food))
        cfg = dict(self.cfg)
        tour.setup(board, food)
        for rep in range(OPENING_ROUTE_ATTEMPTS):
            routes = tour.solve(
                board, pos, tour.cycle, needed, [] if best is None else best[0] + best[1], True, cfg
            )
            lengths = [
                (
                    sum(int(board.distance[v, z]) for v, z in zip([p] + r, r))
                    + int(board.distance_home[r[-1]])
                )
                if r
                else 0
                for p, r in zip(pos, routes)
            ]
            val = max(lengths) + 0.075 * sum(lengths)
            if val < best_cost:
                best = routes
                best_cost = val
        tour.initialized = True
        tour.last_plan = dict(zip(ids, best))
        tour.since = -state.data.timeleft
        shared.warm = True

    def encode(self, state):
        """Build one row per move. The first column is its hand-built score; the rest describe goals, danger and team state."""
        board = self.board
        distance = board.distance
        idx = board.cell_id
        shared = self.shared
        i = self.index
        t = (i + 2) % 4
        me = state.get_agent_state(i)
        mate = state.get_agent_state(t)
        position = idx[state.get_agent_position(i)]
        mate_position = idx[state.get_agent_position(t)]
        home = board.home[position]
        n = board.next_cell[position]
        legal_mask = np.asarray([a in state.get_legal_actions(i) for a in NAMES])
        load = me.num_carrying
        other = mate.num_carrying
        if self.prev >= 0 and distance[position, self.prev] > 1:
            self.visit.clear()
            self.goal = -1
            self.kind = -1
        self.visit.append(position)
        self.prev = position
        now = -state.data.timeleft
        left = -now / 4
        getfood = state.get_blue_food if self.red else state.get_red_food
        food = np.array([idx[z] for z in getfood().as_list()], int)
        defended_food = {
            idx[z] for z in (state.get_red_food() if self.red else state.get_blue_food()).as_list()
        }
        if shared.food is not None:
            for z in shared.food - defended_food:
                shared.bites[z] = now
        shared.food = defended_food
        shared.bites = {k: v for k, v in shared.bites.items() if now - v <= 32}
        caps = np.array(
            [idx[z] for z in (state.get_blue_capsules() if self.red else state.get_red_capsules())],
            int,
        )
        enemy = state.get_blue_team_indices() if self.red else state.get_red_team_indices()
        scare = min(state.get_agent_state(j).scared_timer for j in enemy)
        opp_load = 0
        threat = np.full(board.cell_count, 75.0)
        immediate = np.full(board.cell_count, 75.0)
        invaders = []
        for j in enemy:
            o = state.get_agent_state(j)
            xy = state.get_agent_position(j)
            opp_load += o.num_carrying
            if xy is not None:
                shared.sight[j] = (idx[xy], now, o.is_pacman)
            elif j in shared.sight and shared.sight[j][2] != o.is_pacman:
                del shared.sight[j]
            z, stamp, raider = shared.sight.get(j, (board.spawns[j], -1200, False))
            age = (now - stamp) / 4
            if age > 10 or raider != o.is_pacman:
                continue
            if raider:
                invaders.append((z, o.num_carrying, age))
            else:
                eta = np.maximum(distance[z], o.scared_timer) + age * 0.95
                threat = np.minimum(threat, eta)
                if age <= 1:
                    immediate = np.minimum(immediate, eta)
        if any(state.get_agent_state(j).is_pacman for j in enemy):
            for z, stamp in shared.bites.items():
                if not any(distance[z, k] <= 3 for k, _, _ in invaders):
                    invaders.append((z, opp_load, (now - stamp) / 4 + 1.0))
        close = threat[position]
        home_distance = board.distance_home[position]
        g = board.home_gates
        ex = board.away_gates
        score = state.get_score() * (1 if self.red else -1)
        # The rules use the shared TOTAL_FOOD count, not the remaining number of pellets.
        needed = self.win_count - me.num_returned - mate.num_returned
        enemy_needed = self.win_count - sum(state.get_agent_state(j).num_returned for j in enemy)
        mate_goal, mate_goal_kind, stamp = shared.plan.get(t, (-1, -1, -99999))
        if now - stamp > 12:
            mate_goal = -1
            mate_goal_kind = -1
        # Columns: food, capsule, deposit, chase, intercept, fallback.
        cfg = self.cfg
        goal_scores = np.zeros((5, 6), float) - 150.0
        goal_cells = np.zeros((5, 6), int) - 1

        def offer(kind, z, val, dist=None):
            z = np.atleast_1d(z).astype(int)
            val = np.broadcast_to(val, z.shape) + ((self.kind == kind) & (z == self.goal)) * 0.9
            distances = distance[np.ix_(n, z)].astype(float) if dist is None else dist
            rr = val[None, :] - distances
            ix = rr.argmax(1)
            vv = rr[np.arange(5), ix]
            better = vv > goal_scores[:, kind]
            goal_scores[better, kind] = vv[better]
            goal_cells[better, kind] = z[ix[better]]

        # Price crossing routes and traps by the race to a visible defender, not Manhattan distance.
        def route(z):
            dist = distance[np.ix_(n, z)].astype(float)
            if home and threat[ex].min() < 8:
                toll = 3 * np.maximum(
                    0, 5 - np.maximum(0, threat[ex] - distance[position, g] * 0.65)
                )
                if toll.max() > 0:
                    paths = (
                        distance[np.ix_(n, ex)][:, :, None]
                        + distance[np.ix_(ex, z)][None, :, :]
                        + toll[None, :, None]
                    )
                    dist = paths.min(1)
            return dist

        if len(food):
            mat = distance[np.ix_(food, food)].astype(float)
            dens = (mat <= 3).sum(1) - 1
            partnership = (
                np.minimum(
                    7, np.maximum(0, distance[position, food] - distance[mate_position, food] + 2)
                )
                * 0.7
            )
            if mate_goal >= 0 and mate_goal_kind in (0, 1):
                partnership += (
                    np.maximum(0, 6 - distance[mate_goal, food])
                    * (distance[mate_position, food] <= distance[position, food] + 3)
                    * 1.35
                )
            margin = (
                threat[board.dead_end_exit[food]]
                - 0.76 * distance[position, food]
                - board.dead_end_depth[food]
                - distance[food, board.dead_end_exit[food]]
            )
            trap = np.minimum(13, np.maximum(0, 3 - margin)) * (board.dead_end_depth[food] > 0)
            risky = np.maximum(0, 4 - np.maximum(0, threat[food] - 0.7 * distance[position, food]))
            # Value a sequence of distinct pickups instead of a single nearest pellet.
            mat[np.diag_indices(len(mat))] = 100
            tail = (
                np.min(mat + partnership[None, :] * 0.30, axis=1) if len(food) > 1 else np.ones(1)
            )
            travelcost = np.minimum(6, tail)
            val = (
                0.63 * np.minimum(6, dens)
                - 0.63 * travelcost
                - partnership
                - 2.2 * risky
                - 1.8 * trap
            )
            routes = shared.tours.plan(
                board, food, position, mate_position, i, now, needed - load - other, threat, cfg
            )
            ownroute = routes[0]
            strength = cfg.get("tour", 10.0)
            if ownroute:
                val -= 0.72 * np.isin(food, routes[1]) * strength
                # A cheaper food on our corridor is still taken en route to a waypoint.
                val += strength * np.where(
                    food == ownroute[0], 1.0, np.where(np.isin(food, ownroute[1:3]), 0.24, 0.0)
                )
            else:
                val -= 0.80 * strength
            offer(0, food, val, route(food))
        if len(caps):
            v = (
                cfg.get("caps", 10.0)
                + 3 * unit((8 - close) / 7)
                + 1.0 * min(4, load)
                - 1.45 * np.maximum(0, scare - distance[position, caps] + 2)
            )
            if mate_goal >= 0 and mate_goal_kind == 1:
                v = v - 12 * (
                    (caps == mate_goal) & (distance[mate_position, caps] < distance[position, caps])
                )
            offer(1, caps, v, route(caps))
        if load:
            canfinish = load >= needed
            collective = other + load >= needed
            bank = (
                cfg.get("bankbase", -11.0)
                + cfg.get("bankrate", 0.65) * load
                + 3 * unit((7 - close) / 6)
            )
            bank += max(0, (other + load) / max(1, needed) - 0.44) * 12 + 3 * unit(
                (home_distance + 4 - scare) / 8
            ) * (scare > 0)
            bank += cfg.get("early", 4.0) * (
                not home and load >= 5 and home_distance <= 2
            ) + cfg.get("tour", 10.0) * bool(len(food) and not ownroute)
            bank += 45 * canfinish + 20 * collective + 35 * (left <= home_distance + 4)
            gatefee = 3.5 * np.maximum(
                0, 3 - np.maximum(0, threat[ex] - 0.7 * distance[position, g])
            )
            offer(2, g, bank - gatefee)
        for z, c, age in invaders:
            mt = distance[mate_position, z]
            dt = distance[position, z]
            base = (
                cfg.get("chase", 6.5)
                + min(c, 12) * 0.85
                - age * 1.35
                - 6 * (not home)
                - 1.1 * load
                - 4 * (board.home[mate_position] and mt + 1 < dt)
            )
            base -= 4 * int(me.scared_timer > 0) + 2.8 * max(0, me.scared_timer - 2)
            offer(3, [z], base)
            escape = distance[z, g]
            intercept = escape - distance[position, g]
            gain = np.where(intercept >= -1, np.minimum(5, escape) * 0.5, -13.0)
            gain -= 0.75 * np.maximum(0, escape - escape.min() - 1)
            offer(4, g, base - 2 + gain + (c >= enemy_needed) * 8)
        if max(goal_scores.ravel()) <= -149:
            offer(5, g, 0.0)
        capstep = np.isin(n, caps)
        foodstep = np.isin(n, food)
        off = ~board.home[n]
        hazard = np.where(off & ~capstep, immediate[n], 75.0)
        catch = np.zeros(5)
        for z, c, age in invaders:
            if me.scared_timer:
                hazard = np.minimum(hazard, np.where(~off, distance[z, n] + age, 75.0))
            else:
                catch += ((n == z) & ~off) * (age == 0) * (16 + min(c, 10) * 2)
        entries = np.asarray([list(self.visit).count(k) for k in n])
        short = np.asarray([list(self.visit)[-6:].count(k) for k in n])
        escape_loss = np.maximum(
            0, 2 * board.dead_end_depth[n] + 1 - threat[board.dead_end_exit[n]]
        ) * (off & ~capstep)
        risk = np.select(
            [hazard < 0.99, hazard < 1.99, hazard < 2.99, hazard < 3.99], [125.0, 55.0, 5.0, 1.6], 0
        )
        local = (
            catch
            - risk
            - 1.2 * np.minimum(15, escape_loss)
            - 0.4 * short
            - 0.1 * entries
            - 1.35 * (np.arange(5) == 4)
        )
        local += 1.4 * foodstep + 2.5 * capstep * (scare < 8)
        bestkind = goal_scores.argmax(1)
        raw = local + goal_scores[np.arange(5), bestkind]
        base = np.clip((raw - np.max(raw[legal_mask])) * 0.58, -12, 0.0)
        # Features never include candidate colours, opponent identifiers, layout IDs or hidden cells.
        context = [
            1,
            home,
            min(load, 12) / 10,
            min(other, 12) / 10,
            min(1, home_distance / 15),
            unit(close / 12),
            unit(scare / 30),
            unit(me.scared_timer / 30),
            unit(left / 180),
            np.clip(score / 15, -1, 1),
            unit(needed / 18),
            unit(enemy_needed / 18),
            unit(opp_load / 10),
            bool(invaders),
            board.home[mate_position],
            len(food) / 35,
            len(caps) / 3,
            min(1, distance[position, mate_position] / 18),
        ]
        rel = goal_scores - np.max(goal_scores[legal_mask], axis=0)
        category = np.max(goal_scores[legal_mask], axis=0) - goal_scores[legal_mask].max()
        features = np.column_stack(
            [
                base,
                np.clip(rel, -4, 4) * 0.5,
                np.tile(np.clip(category / 12, -2, 0), (5, 1)),
                np.eye(6)[bestkind],
                np.clip(local, -25, 20) / 12,
                foodstep,
                capstep,
                np.minimum(10, hazard) / 10,
                unit(me.scared_timer / 20) * off,
                board.dead_end_depth[n] / 8.0,
                short / 5.0,
                entries / 12.0,
                off,
                (np.arange(5) == 4),
                np.tile(context, (5, 1)),
            ]
        )
        return features.astype(np.float32), legal_mask, bestkind, goal_cells[np.arange(5), bestkind]

    def relay_move(self, state, base):
        """Follow the next assigned waypoint when safe; retain the learned proposal near danger."""
        board = self.board
        i = self.index
        m = (i + 2) % 4
        d = board.distance
        p = board.cell_id[state.get_agent_position(i)]
        actor = state.get_agent_state(i)
        mate = state.get_agent_state(m)
        load = actor.num_carrying
        op = [(i + 1) % 4, (i + 3) % 4]
        opps = [state.get_agent_state(j) for j in op]
        need = self.win_count - actor.num_returned - mate.num_returned
        left = state.data.timeleft / 4
        food = {
            board.cell_id[z]
            for z in (state.get_blue_food() if self.red else state.get_red_food()).as_list()
        }
        caps = [
            board.cell_id[z]
            for z in (state.get_blue_capsules() if self.red else state.get_red_capsules())
        ]
        rem = [z for z in self.shared.tours.last_plan.get(i, []) if z in food]
        takehome = bool(
            load
            and (not rem or load + mate.num_carrying >= need or left <= board.distance_home[p] + 5)
        )
        if not takehome and not rem:
            return base
        nearby = []
        enemy_ghosts = 0
        for j, e in zip(op, opps):
            if e.is_pacman:
                continue
            enemy_ghosts += 1
            seen = self.shared.sight.get(j)
            if seen and not seen[2] and -state.data.timeleft - seen[1] <= 30:
                nearby.append(
                    (seen[0], float(e.scared_timer), (-state.data.timeleft - seen[1]) / 4)
                )
        heat = np.full(board.cell_count, 100.0)
        for z, t, age in nearby:
            heat = np.minimum(heat, np.maximum(d[z], t) + 0.7 * age)
        if (
            self.kind == 3
            and self.goal >= 0
            and board.home[p]
            and d[p, self.goal] <= 2
            and not actor.scared_timer
        ):
            return base
        cfg = self.cfg
        if cfg.get("safe", 1) and board.home[p] and not load and actor.scared_timer == 0:
            for j, e in zip(op, opps):
                xy = state.get_agent_position(j)
                if (
                    e.is_pacman
                    and xy is not None
                    and e.num_carrying >= 4
                    and d[p, board.cell_id[xy]] <= 3
                    and self.kind in (3, 4)
                ):
                    return base
        n = board.next_cell[p]
        legal = np.asarray([x in state.get_legal_actions(i) for x in NAMES])
        gates = board.home_gates
        if takehome:
            t = int(gates[np.argmin(d[p, gates] + 2.8 * np.maximum(0, 4 - heat[board.away_gates]))])
            kind = 2
        else:
            t = rem[0]
            kind = 0
        timer = min(e.scared_timer for e in opps)
        if caps and not takehome:
            slot = self.protected_tour(state, food, caps, opps)
            if slot >= 0 and (
                nearby
                or (
                    enemy_ghosts
                    and (not board.home[p] or board.distance_home[p] <= 5)
                    and d[p, slot] + d[slot, t] - d[p, t] <= 4
                )
            ):
                t = slot
                kind = 1
        if (
            not board.home[p]
            and heat[p] < cfg.get("danger", 6)
            and not (t in caps and d[p, t] <= 2)
        ):
            return base
        if (
            board.home[p]
            and heat[board.away_gates].min() < 4
            and self.kind == 1
            and kind != 1
            and self.goal >= 0
            and d[p, self.goal] < 6
        ):
            return base
        dest = d[n, t].astype(float)
        if board.home[p] and not board.home[t] and np.min(heat[board.away_gates]) < 8:
            fee = 3.0 * np.maximum(
                0, 5 - np.maximum(0, heat[board.away_gates] - d[p, gates] * 0.60)
            )
            dest = (d[np.ix_(n, board.away_gates)] + d[board.away_gates, t] + fee).min(1)
        if takehome and t == p:
            return base
        walks = ~board.home[n]
        is_cap = np.isin(n, caps)
        danger = np.where(walks & ~is_cap, heat[n], 100)
        avail = legal & (danger > 1.01)
        if not np.any(avail):
            return base
        nxt = rem[1] if kind == 0 and len(rem) > 1 else -1
        v = (
            -dest
            - 0.8 * np.maximum(0, 3.15 - danger)
            + 0.26 * np.isin(n, list(food))
            + 0.42 * is_cap * (timer < 8)
        )
        v -= 0.03 * np.array([self.visit.count(z) for z in n])
        v += 0.025 * (np.arange(5) == NAMES.index(base))
        if nxt >= 0:
            v -= 0.018 * d[n, nxt]
        v -= 0.5 * (np.arange(5) == 4)
        a = int(np.where(avail, v, -1e7).argmax())
        self.goal = t
        self.kind = kind
        self.shared.plan[i] = (t, kind, -state.data.timeleft)
        return NAMES[a]

    def protected_tour(self, state, food, caps, foes):
        # Insert power pellets into BOTH collection routes jointly. A detour by the
        # shorter route may be free for the team. Price overlap of the two timers.
        board = self.board
        distance = board.distance
        shared = self.shared
        i = self.index
        ids = tuple(sorted((i, (i + 2) % 4)))
        pos = [board.cell_id[state.get_agent_position(j)] for j in ids]
        now = -state.data.timeleft
        if not caps or len(caps) > 3:
            return -1
        routes = [[z for z in shared.tours.last_plan.get(j, []) if z in food] for j in ids]
        sig = (
            tuple(caps),
            tuple(route[0] if route else -1 for route in routes),
            shared.tours.since,
        )
        cached = getattr(shared, "capsule_cache", None)
        if cached and cached[0] == sig and now - cached[1] < 16:
            return cached[2].get(i, -1)
        timer = min(e.scared_timer for e in foes)
        seq = []
        end = []
        slots = []
        for h, (p, route) in enumerate(zip(pos, routes)):
            g = int(
                board.home_gates[np.argmin(distance[route[-1] if route else p, board.home_gates])]
            )
            way = [p] + route + [g]
            acc = np.r_[0, np.cumsum(distance[way[:-1], way[1:]])]
            end.append(int(acc[-1]))
            seq.append(way)
            for j in range(len(way) - 1):
                slots.append((h, j, int(acc[j]), way[j], way[j + 1]))
        idx = np.array(slots, int)
        actor, rank, stamp, p, t = idx.T
        crossing = [max(0, int(board.distance_home[z]) - 1) if board.home[z] else 0 for z in pos]
        start = max(timer, min(crossing))
        span = max(end) + 5

        def integral(x):
            u = np.maximum(0, np.minimum(x, span) - start)
            return 0.65 * u + 0.40 * u * u / max(1, span - start)

        def details(c):
            return distance[p, c] + distance[c, t] - distance[p, t], stamp + distance[p, c]

        options = {}
        if len(caps) >= 2:
            c1, c2 = caps[:2]
            detour1, t1 = details(c1)
            detour2, t2 = details(c2)
            same = actor[:, None] == actor
            a1 = t1[:, None] + np.where(same & (rank < rank[:, None]), detour2, 0)
            a2 = t2[None, :] + np.where(same & (rank[:, None] < rank), detour1[:, None], 0)
            protection1 = integral(a1 + 40) - integral(a1)
            protection2 = integral(a2 + 40) - integral(a2)
            overlap = np.maximum(
                0, integral(np.minimum(a1, a2) + 40) - integral(np.maximum(a1, a2))
            )
            protected = protection1 + protection2 - overlap
            e0 = end[0] + (detour1 * (actor == 0))[:, None] + detour2 * (actor == 0)
            eB = end[1] + (detour1 * (actor == 1))[:, None] + detour2 * (actor == 1)
            cost = (
                np.maximum(e0, eB)
                + 0.22 * (detour1[:, None] + detour2)
                - CAPSULE_PROTECTION_VALUE * protected
            )
            cost += 10000 * (same & (rank[:, None] == rank))
            ia, ib = np.unravel_index(cost.argmin(), cost.shape)
            for z, slot in ((c1, ia), (c2, ib)):
                if rank[slot] == 0:
                    options[ids[actor[slot]]] = z
        else:
            z = caps[0]
            e, times = details(z)
            v = integral(times + 40) - integral(times)
            cost = (
                np.maximum(end[0] + e * (actor == 0), end[1] + e * (actor == 1))
                + 0.22 * e
                - CAPSULE_PROTECTION_VALUE * v
            )
            k = int(cost.argmin())
            if rank[k] == 0:
                options[ids[actor[k]]] = z
        shared.capsule_cache = (sig, now, options)
        return options.get(i, -1)


# Frozen parameters (input -> 64 ReLU -> 32 ReLU -> one correction per move).
# Keep these with the entry point so the contest runner needs no model file or ML framework.
def _tensor(shape, values):
    return np.fromstring(values, sep=" ", dtype=np.float32).reshape(shape)


NETWORK_WEIGHTS = (
    _tensor(
        (47, 64),
        """
0.0377980061 0.0938341692 0.027112117 0.0570668206 -0.142283499 -0.0414765403 0.0922987908
-0.0393379517 0.0899193287 -0.150953948 0.0222075079 -0.164304927 -0.088045314 -0.162409037
0.107320286 0.0330653302 -0.140420511 0.0337658301 -0.0725171044 0.0115937674 -0.00581812626
-0.0183956753 0.183312491 -0.173576698 0.113630362 0.169336319 -0.203229889 0.0555629581
0.195241973 -0.186730683 -0.191682786 0.00614440208 -0.0259865839 -0.114245683 0.07753966
0.0244457964 -0.0596636944 0.0419450551 0.1222011 -0.178809732 -0.0312559567 0.00520837866
-0.0100705475 0.0320937447 -0.0322837308 -0.0649733841 -0.135516271 0.0387251005 -0.108285144
-0.129520595 -0.176150262 -0.0451979749 0.149953425 0.0929157957 0.105960421 0.0912884548
0.155141965 -0.0868845508 0.193048045 -0.0724133849 -0.0232337266 0.00902472343 -0.107166104
0.0959023088 -0.0133237103 0.138838843 0.023870023 0.0176432375 -0.0625372231 -0.165317729
0.126784593 0.170668483 0.0962573662 0.12752153 -0.2302742 0.103852078 0.108813316
-0.00398861431 -0.0215750113 0.00574843679 -0.116351411 0.11877206 -0.202096209 0.130116895
0.0338757113 -0.292210996 -0.0166672841 -0.0967065021 0.0410652049 0.0903521255 3.10730684e-05
-0.0847558454 0.0809100941 -0.0510735326 0.148687229 -0.0472331606 -0.0448646545 -0.127121121
-0.215778053 -0.097503081 0.126457945 0.0372349545 0.00102464634 0.0917469263 -0.144862056
0.189827755 0.236652583 -0.209530398 -0.00170330936 -0.195726469 -0.120037071 0.0232271478
0.0952619091 -0.0139415534 -0.059150435 -0.26592955 -0.179667294 -0.0655754432 -0.140436262
-0.198514491 -0.0675951466 0.0672562271 0.0690260008 0.0661487207 -0.0014631697 -0.117570795
-0.101741388 0.037423376 0.00131529209 0.0854880661 -0.113123186 0.03879546 -0.0184795465
-0.0175574459 -0.102627262 -0.107718274 0.0754642934 -0.0423704684 0.280336946 0.00704851793
0.0517744869 0.0531591997 -0.0771430135 0.0461332463 -0.0700098574 0.0803417042 -0.0413323604
0.00445184018 -0.0197217483 0.012055804 0.159820825 -0.0522700101 0.0848651826 -0.049084004
0.0974578932 0.0733269677 0.0508167222 -0.0971814021 0.101832159 -0.0375083052 0.0144805163
-0.0803123191 0.0371239558 -0.0200414378 0.00366153498 0.17328687 -0.0977425426 0.187764555
0.0332397223 0.112275958 0.158719689 -0.161390588 0.000117026524 -0.0438552089 -0.032035429
0.18006888 -0.0453164503 0.16376774 0.0232814718 0.0605106577 -0.152420729 -0.0582787953
-0.0203583688 0.0418340564 0.0926947519 -0.00891425647 -0.0027748514 -0.0198609829
0.0327871107 0.0558369569 0.0789190233 -0.106149666 0.115815915 -0.0686181039 0.0207941215
0.0450838618 0.0707701668 -0.025930889 -0.0975757018 -0.051184278 -0.139221191 -0.00379174971
-0.0963313952 -0.015124457 -0.0529711954 -0.00485866889 0.142780378 -0.0780028477
-0.0707834214 -0.0871853456 0.014321954 -0.0795427859 -0.0247596763 0.00757915294 -0.11858739
-0.083160609 -0.104445383 -0.071552366 -0.0874781013 0.294829369 -0.162723526 0.126780331
0.0809099898 0.0341608636 -0.0400359817 0.00683498429 -0.0170941092 -0.133408293 -0.191003233
-0.216523871 -0.185898036 -0.0515848249 0.00803477038 -0.112009525 -0.127046287 -0.0291741937
0.0862803683 -0.0771870762 0.393069506 -0.0739832744 -0.208178222 0.0854456574 0.00142985152
0.168963239 -0.371225268 -0.0833758414 -0.0720246881 0.0653149337 -0.0136969769 -0.0877962708
-0.0274832956 -0.0466853902 0.0240009744 0.0233904608 0.110083073 -0.00656635966 0.128193691
-0.0665969029 0.0179897174 0.0106911566 0.141000941 0.0186313465 0.0705629736 0.0218873993
-0.131067976 -0.149833962 0.252010822 0.0417457037 -0.0647769272 -0.0057398444 0.0609954
0.0296138208 0.0387119949 0.00850030407 0.275252134 -0.0513456613 -0.0351097062 0.0387035906
-0.0923620388 -0.114217602 -0.0296261851 -0.0901147276 -0.00174725358 -0.0345803872
0.0867067277 0.0669537485 -0.000708973035 -0.0987680331 0.0308819059 -0.0304585826
-0.0823499113 -0.0103553198 -0.00805978104 -0.183823645 0.0606490411 -0.064127028 0.21195969
-0.0997175351 0.169006824 0.0455977134 -0.0838496909 0.0924330801 0.21948573 -0.146743134
0.0383232497 0.0495904498 -0.0225906223 -0.144598201 -0.134817183 0.144634798 -0.133570656
-0.0955143794 0.0225450657 -0.00972161535 0.0542305894 -0.00726770982 -0.0832168162
0.00849843584 -0.0718597099 0.0438898355 -0.106755011 0.116749354 0.0358443372 -0.014391413
0.0198826175 -0.218413502 0.0544152297 -0.0377481654 0.0812769085 -0.06104476 0.321474552
-0.034690313 0.0686211213 -0.116299063 -0.0177443065 -0.0387165323 0.0360023268 -0.157283112
0.0685617477 -0.0401007459 0.0403338708 -0.00290211756 -0.0348166786 -0.0831879303
-0.118860766 -0.0515010655 -0.0387903415 0.0704809502 -0.0308922473 0.101312056 0.0074957516
0.0616276003 -0.0257055219 0.106852412 0.0873253942 -0.0233812183 -0.0921552181 0.1174988
-0.163415626 0.0642039776 -0.00660555111 0.0103818057 -0.0798515156 0.0656705946 0.121139705
0.0506627336 -0.135304615 -0.107862167 -0.11494977 0.0301597156 0.0779939443 -0.0033706238
-0.0309434123 -0.175960645 0.104563728 -0.0770104453 -0.0626371652 -0.0214735102 -0.0304601602
0.0467705466 0.00190574105 0.0796860904 0.0720581785 -0.034652967 0.212305412 -0.114494778
-0.0453957915 -0.0570550486 0.0731424764 -0.164922073 -0.0161731225 -0.0618474036
-0.000189090279 -0.042935472 -0.0971546099 -0.075545989 0.0638623759 -0.00472561177
-0.102757022 0.0490036085 0.193809643 -0.113549098 0.0313471965 0.00619281689 -0.0785121396
0.104488894 -0.0142404977 0.125896201 0.0303582568 -0.120074697 0.0418896936 -0.0894178525
0.0586025305 0.106524363 0.208983734 0.0379635878 -0.00313927885 0.089221485 0.150741965
0.104624696 0.106227688 -0.0167277902 0.0899268016 -0.0550372712 0.0129184918 0.0568858348
0.0441996157 0.0226778686 -0.220518827 0.0018170859 -0.0958521441 0.0769830123 0.258396775
0.0654254258 0.0201750044 0.0187127851 0.0953439176 -0.156803265 -0.123259515 0.0559483767
-0.0899473429 0.0123936189 0.0148875294 0.150278047 0.0983330533 -0.00852262322 0.137795314
0.0708809569 -0.0959530249 0.0158414897 -0.0142582124 -0.054777246 -0.132863268 -0.180826545
0.00313528674 0.130355701 0.10688176 0.0954941884 -0.115914345 -0.0108519122 0.153719693
-0.121339701 0.227915347 -0.10700608 0.121556565 0.131407157 0.0652763993 0.140809909
-0.028199045 -0.218262061 0.00331339566 -0.100490622 0.112867303 -0.0644329041 0.00784132909
0.0667584985 -0.121680439 -0.0962749645 -0.0441224352 0.113396108 0.20682472 -0.0779530182
-0.0997693315 0.0251453873 0.0829844698 -0.0919562951 -0.0163721554 0.105069302 -0.144390702
-0.0915632099 0.103802241 0.20694232 -0.0567441322 -0.0833382979 -0.0500068963 0.0376667567
-0.031744875 0.123178057 -0.0320875123 -0.121826686 -0.0887476653 -0.10239464 0.0744376555
-0.124482863 0.0687474385 -0.0557321571 0.00662931846 -0.0493351109 0.0294804778 -0.0705491826
-0.0540972985 -0.0167858545 -0.0323691778 0.049862992 0.0274150036 0.0547573566 0.00269489572
-0.0785290748 0.0485046506 -0.0132644624 -0.0397866145 0.115417756 -0.0777060539 -0.0347303487
0.03828872 -0.142754719 0.0981898829 -0.0467084423 -0.047012426 0.114054546 -0.0292122494
0.144676462 0.0527832098 -0.060881298 -0.120934956 0.00118050748 -0.0419169478 -0.00221807533
-0.00366906333 -0.0276767351 -0.0733813494 -0.0185234491 0.0273191743 0.0299011804
0.00268057082 -0.0755169839 -0.15952979 -0.039342802 -0.149779513 -0.0361939408 0.00101285393
-0.00371378823 -0.210292995 0.0806536153 -0.117076486 0.0953655913 -0.0408686958 -0.0705905482
0.111590877 0.0829616189 -0.0621671714 0.114836678 -0.0785401538 -0.149332657 0.105112433
-0.145957649 -0.165565684 0.0269834902 0.0688704848 0.0276792683 -0.0715477839 -0.142493203
-0.0701455623 0.0312131587 -0.101803839 -0.181350976 0.0276273191 -0.0274485387 0.0440727398
0.0814746842 -0.0565520935 0.0357345454 0.0457478054 0.117774755 -0.147379011 -0.10734269
0.0576476082 -0.115015566 0.0406196415 0.00313250534 0.0703125149 0.0548736565 0.180848032
0.0596021339 -0.00525961677 -0.0156986061 0.0903295502 0.192205667 0.073686637 -0.0745647326
-0.078383036 -0.123354726 -0.120020106 -0.204605624 0.0705086589 0.0273269936 0.00676404312
0.179177284 0.0551178977 0.127044067 -0.156734735 -0.0356532894 0.0428376645 -0.0769291297
0.0312220436 0.00027425788 -0.0123141892 -0.0602242015 0.0353064649 0.0284469854 0.0443923883
-0.102369219 -0.125074282 -0.108308531 -0.107647784 -0.110734574 -0.0355029143 -0.0331234969
-0.010178118 0.120094165 0.0750617608 0.0542344637 0.0352747962 0.0260229334 0.0508942679
0.0303419139 0.124830835 0.0919133648 -0.102630325 0.0749074444 -0.0221578106 0.0061471588
-0.0672355071 -0.0205927417 -0.0149084339 -0.171965227 0.123535559 0.000105108607 0.0810781866
0.0525344908 -0.0990201011 -0.11125885 -0.024989998 -0.150322795 -0.151273936 0.139906079
0.055895295 0.0220434107 -0.0664907247 -0.026706364 0.0318494625 -0.137239918 0.117406145
-0.0123941544 0.0261306744 0.0171317887 0.0997897685 0.031245634 0.107712515 -0.0971191898
-0.168669567 -0.00793440174 0.0263553951 0.144584328 -0.0165921748 0.0319883637 -0.0218018889
-0.0358166657 0.0909284726 0.0904796273 -0.160279527 -0.0380506366 -0.108447336 -0.0352652669
0.0821142793 0.0295928121 0.171243012 -0.123844072 0.101416633 0.0524166897 -0.0979362428
0.0498343557 0.102154158 0.0152354632 -0.050079722 -0.0261795837 0.0927321985 0.134219244
-0.0317673087 0.0388636254 -0.0353512764 -0.164642692 0.0820121393 -0.137906522 -0.0581355281
-0.091828689 -0.0219416022 -0.13281171 -0.0293168426 -0.208639875 0.0786318108 -0.0489345193
0.0411716327 -0.0208611861 -0.115019053 0.063065134 -0.173871458 0.0807260126 -0.172619894
-0.0171853323 -0.009903837 -0.0490077883 -0.0711231157 0.0129755279 -0.02705542 -0.0476438254
-0.00409811689 0.0643600002 0.00655196281 -0.00549713522 -0.0270723291 0.0515001304
-0.00288245757 0.021201957 0.0135622621 -0.00479869451 0.126663297 0.0029087835 -0.0201889891
-0.0395032279 -0.0653608516 -0.088902384 0.0864228085 0.00395704713 0.0112957973 0.0248261411
-0.142358512 0.0377816856 0.127811849 -0.170307875 0.0589521341 0.0899830684 -0.094207108
0.00796595495 -0.123534694 0.0901740566 0.11598336 -0.222212076 0.0994851738 0.0501371771
-0.147385716 0.167625815 -0.0948798582 -0.0110188546 -0.0403887108 0.0198973063 -0.0345627926
0.00724269077 -0.0608228445 -0.111248665 -0.0307219531 0.125041753 -0.125005856 -0.153156966
0.0836475939 -0.0839336663 -0.155748054 -0.104522891 0.0828328356 -0.0709627047 0.0639522076
0.0944437459 0.0962833762 -0.0220533498 -0.13324739 -0.0560259968 0.0759372786 0.113461062
0.164333493 -0.199686885 -0.18183066 -0.129174069 0.0258242898 -0.0320733264 0.0231442861
-0.132168055 -0.112301521 0.0998260751 -0.00875456166 0.0552778803 -0.120100677 -0.0466973074
0.0826924071 0.141324103 0.159196526 -0.0994917378 -0.145032883 -0.0581387579 0.0631476417
0.0642324835 0.101362981 0.0386335514 0.0672649369 -0.0626219139 0.106351092 -0.0563283153
0.119270727 -0.127860457 -0.0557390302 -0.0623515286 -0.0247889664 -0.181704208 -0.0562039427
-0.030043887 0.010666687 -0.129116595 -0.0568498708 0.111641668 0.0752561614 0.0312301144
-0.0796319246 0.0435881391 0.0397815518 0.14055483 0.00744683156 -0.096403785 -0.0728356987
0.0700912103 -0.0811035559 -0.0527707189 -0.0224137306 0.116872154 0.139057785 -0.124019958
0.136427656 -0.1238361 -0.0254220515 -0.0577534474 0.0188917965 0.0293585937 -0.10522715
-0.0745726302 0.0742576867 0.121124029 0.0277882852 -0.0950793177 0.0344359465 0.10885568
-0.0599436685 -0.0685817674 0.16905877 -0.0392345041 0.111469574 -0.173888624 0.0151602672
-0.0295415875 0.11217159 0.0922725871 -0.0690349191 0.057332132 0.114958636 0.0508727096
0.137355074 0.00772578409 0.0752737075 -0.109213993 0.0909336731 0.0302860998 0.04271245
0.0991017967 0.0333585218 -0.00998786557 -0.0477375053 0.047516644 -0.0234358385 0.0811168328
0.0643103272 0.147805199 0.155626893 0.0432095751 0.00549050001 0.14531669 -0.0930976644
0.00434967875 0.00233332766 0.108277299 -0.0538866259 0.00786491856 -0.101110801 -0.208341211
0.0973084792 -0.0516769774 -0.10316854 0.0206558667 -0.0402944088 0.0443652011 -0.109808847
-0.0463476516 -0.135305017 0.0558570251 0.0876134858 -0.077272661 -0.0352886058 -0.0694936588
0.167507902 -0.00535539864 -0.0437579826 0.132679507 0.116782606 0.101317964 0.0226839893
0.0804150999 -0.0850535855 0.00942279398 0.0935380906 -0.129096434 0.0306749009 -0.158355042
0.00337209227 -0.0661764368 0.192379668 -0.121195987 -0.0540017411 -0.0402135402 -0.0634761974
0.0682404339 0.130913347 0.0103152953 -0.0063634715 0.0710572004 -0.302199364 0.173909262
0.0913149863 -0.0707523599 0.0296574868 -0.0279918592 0.0931836218 0.0598601289 0.176330462
0.132240191 -0.143158764 -0.0523152128 0.140805796 0.0810242817 0.174942985 -0.0825907886
-0.00651954021 -0.0192139354 -0.0130896531 0.0468858406 0.226856172 -0.010955723 0.0607154407
0.0503262132 -0.053921707 0.0696259066 0.117373563 0.236866623 -0.0335429348 0.0660588965
0.133546904 -0.0411545523 -0.221690133 0.132243276 -0.20087035 0.106609456 -0.0135957599
0.106893569 -0.181903541 -0.488837004 -0.250451952 -0.0653466806 -0.0112894922 -0.0413713269
-0.104126737 -0.0907723159 0.0772708431 -0.136313915 0.0768573284 0.0112269232 -0.125928268
0.0513520986 -0.240073472 0.0133934533 0.0820598826 -0.0396664068 -0.0631648004 0.061568711
-0.109878965 -0.0829766765 0.116169974 -0.0752597228 0.116417728 0.0148939556 -0.255991578
0.168971345 -0.237017602 -0.0264186375 0.256446064 -0.137854993 0.0272365548 0.13143681
-0.340406954 0.0922126845 0.196794569 0.148829252 0.0235840138 -0.0928805098 -0.0682429895
0.0297768097 -0.0109032178 0.152127236 0.210778311 0.157065153 0.0138255553 -0.122769147
-0.035515964 0.0775553137 0.0237118285 -0.0965561122 -0.0246288106 -0.227575406 -0.055336982
0.0791756511 -0.0146730635 -0.0705900341 0.0471363254 -0.107720293 -0.191368118 0.12728627
0.0155441277 0.0399232395 0.0684175193 0.097942099 -0.0063498104 0.0906965137 0.0791146904
-0.0127445366 0.10394039 -0.00466801925 -0.100324571 -0.0119231297 0.151267648 0.106027327
0.0693861544 0.392498046 -0.205287606 -0.0799332559 -0.20733127 0.0155453822 0.0543910228
-0.0372378901 0.0275201295 -0.0520904288 0.0523191281 0.115785472 -0.0447938591 0.0484646112
-0.13322863 0.0158992112 0.0667091385 -0.0980497226 -0.0923581645 -0.0508145802 0.0112350304
0.0496181361 -0.0905298069 0.111786567 -0.0295676589 -0.0270037428 -0.106214494 0.156021148
0.179238066 0.0824883282 0.0030445247 0.0261383913 -0.0122836819 0.165994093 -0.181753382
0.159597099 -0.159529239 -0.0532285944 -0.080138512 0.0309940726 0.0197906699 0.203074753
0.105250902 -0.0579158366 -0.339623928 0.054673858 -0.246599451 0.0930777043 -0.0697342902
0.0544263348 0.0108909206 0.159227535 0.135738403 0.0475241467 -0.32150954 0.0929808244
0.0326783285 -0.119785123 -0.0104897078 0.0654721484 -0.0787333474 0.0904559642 0.00260664616
0.0914288312 -0.140535444 -0.352968305 0.224066123 -0.0290005784 0.0604534075 0.0373216644
-0.310226202 -0.0262812059 0.097040467 -0.0491052195 -0.0574295521 -0.20016028 -0.238731548
0.104573466 -0.000176713394 -0.0945796743 0.203170374 -0.0415821038 -0.0739849433 0.112741709
0.0573161133 0.0923079699 0.0196021479 0.0669151545 0.105560347 0.116022795 -0.228432283
0.194214821 -0.0060923053 -0.361009389 0.0163389631 0.0625889376 0.00284227659 0.119211033
-0.106657915 0.14571172 -0.0197145678 -0.0902407542 -0.121270612 0.124621741 0.109125912
-0.113883935 0.0449115597 -0.0843411013 -0.201764032 -0.0873496458 -0.357760519 -0.134341508
0.303919852 -0.0624311939 -0.00749931531 -0.0859143585 -0.00125068752 -0.238076955 0.175836384
0.0906451121 0.0544893257 -0.189366683 0.0150976824 0.11418736 -0.0783563778 -0.0899497792
0.111428991 -0.0837593228 -0.165618762 0.153809994 -0.0851774141 -0.0216304008 0.0482831933
0.0353207737 -0.185905561 0.0781241357 -0.206866637 -0.0304298047 0.11831826 -0.0475556366
0.0861385763 -0.0192928258 -0.0734784231 -0.0409683622 -0.029481018 0.203358084 -0.0999858826
0.00880497973 -0.160455942 -0.142927229 -0.0828925595 -0.0516079552 -0.116737053 0.120647311
0.0869138986 -0.0929344669 0.173044339 -0.00860007759 -0.15962483 0.080809541 -0.00992111489
0.0828986913 -0.323590159 -0.278751373 0.056413047 -0.204448938 0.00553239789 -0.0490270257
-0.0578147247 -0.170801759 -0.236195162 -0.0670109168 -0.383749783 0.211092994 -0.178745568
0.16126582 -0.274801403 -0.152371228 -0.0680317581 -0.115601495 -0.0810970813 0.0603679977
-0.1014814 -0.0144667551 -0.255818516 0.151742145 -0.0494780429 -0.283810407 0.0166282877
0.247201428 -0.050262671 0.0558234639 -0.0663435683 -0.0407675765 0.0871758685 0.054378096
0.0196114536 -0.17179206 -0.0855508223 -0.483572841 -0.128300846 -0.0647187978 -0.246796861
-0.195170179 -0.0540058799 -0.112233475 0.168895677 -0.135813504 -0.0735563487 -0.3860645
0.00508213229 -0.0161446817 0.0242188014 0.0564821288 -0.127934113 -0.139895946 0.39258194
0.0759699047 -0.106168456 -0.265556067 0.0719563067 -0.119606465 0.200615525 0.120132528
-0.0495037138 -0.340953976 0.203401625 -0.0260134116 0.0680073351 0.0677249953 0.2101845
-0.0770087689 0.117491014 0.00668626279 -0.148431882 0.104220808 0.0359625332 -0.0084667597
0.0053710253 0.159951702 -0.136222646 0.0390939079 0.0969083309 0.170569956 0.0331362598
-0.0996469557 0.0972597748 0.153911203 -0.185150698 -0.004081544 0.0734202489 -0.0802448466
0.00613611517 -0.0798768476 -0.0848838463 -0.0473591499 0.027013829 0.0691303685 0.00763744861
0.132439345 -0.147447988 0.0875392109 -0.108170249 0.118335895 -0.165541992 0.0887713507
0.0415169038 0.0286519267 -0.220959395 0.122641131 0.143464357 0.196089625 -0.000340787607
-0.0297794156 0.0573125333 0.0729216188 0.189613 0.0774893463 -0.121509686 -0.0927544385
0.148754179 0.0151857492 -0.179366961 0.21911408 -0.0134830195 0.0298481919 -0.0209521912
0.321768731 0.14394933 -0.221177965 0.0856101215 -0.0392589457 -0.0328330025 -0.0778602958
-0.00287571223 -0.0609766431 -0.0105202245 -0.0597381517 0.0426426381 0.0518591367
0.00517656934 0.241006643 0.113919139 -0.051231984 -0.155760065 0.0407285392 -0.0434278883
-0.0236115865 0.162244454 0.118173398 -0.0514431559 0.0914773121 -0.143977687 -0.0470863096
-0.035889063 0.0112239625 0.0285254475 0.0190276969 0.0752469227 0.130282253 -0.097426042
-0.123624824 -0.0800856128 -0.0353386104 -0.121142522 -0.0574324504 -0.058516819 -0.138277784
0.0164253414 -0.029990714 0.28963393 0.0119629707 0.0515197553 0.0351458266 0.0317109227
0.106312633 0.0300855488 0.00098082074 0.27013278 0.137832135 -0.0637554601 0.1164952
-0.117559671 0.0451821536 -0.0993578732 -0.202188715 -0.0938772708 -0.08607205 0.0531451367
-0.0573093593 -0.0645487532 -0.0676580146 0.119222514 0.0660176277 -0.096334286 0.0114629753
0.00506848237 0.0079227481 0.214522585 -0.0350096785 -0.0609333664 0.0398609824 0.0915358961
0.166917726 -0.0370609239 -0.0544195883 0.00409147982 0.127326846 -0.0122767342 -0.179552183
0.154693052 -0.0109060956 -0.210705444 -0.0370325856 -0.337764591 0.193358377 -0.18378295
0.0599784404 -0.241455197 0.0455306731 0.191467226 0.115843654 -0.146143407 0.0685430244
-0.0310371313 -0.0541519709 0.132147685 -0.0816440135 -0.0585999638 -0.0930451825
-0.0443685465 0.0354048088 0.0590218306 0.0916502625 0.0349992029 -0.0868749991 -0.050670024
0.115513705 0.107793584 0.1005098 -0.107427545 0.0621960573 -0.0148898754 0.203494787
0.220609993 0.0567020848 0.0390454158 0.0511317849 -0.021912517 0.10448312 -0.159489915
-0.0734853372 0.0646023303 0.0514131896 -0.0305549745 0.114704616 -0.0616283566 -0.0940153673
-0.229039863 -0.00139606174 -0.0261584111 -0.0700078383 0.0343662277 -0.152486995 0.0787664875
-0.14207527 0.0785282552 0.150778547 0.164878085 0.0594463982 -0.0176441427 -0.0544963591
-0.0138016827 -0.0134228328 0.141070887 -0.183813974 -0.413481861 0.0057860557 0.0408890098
-0.0395752043 -0.153349131 0.0920217484 0.0813316554 0.0683981106 -0.0217226576 -0.0998685583
0.0637155175 0.0914817229 0.153650776 0.131983921 0.0258885007 -0.0033717358 0.146010384
-0.196212977 -0.109970897 -0.0148341907 -0.0164166167 0.159800962 0.0150630521 0.0722150579
0.0285186265 -0.0828151703 -0.114234067 0.0442338362 -0.207403764 -0.15372093 -0.0183024108
-0.0805014744 0.101209424 -0.11547222 0.0574155524 -0.195685118 -0.0455790907 0.0304069351
-0.148093566 0.012516927 -0.0230611823 0.00483197952 0.131273493 -0.0698168501 0.0619542152
-0.00184136699 0.0948083624 -0.0526865311 -0.230913267 0.109327279 -0.140452668 -0.07486891
-0.112891339 -0.0179405995 -0.0283827428 0.0504688323 -0.0570517257 0.0348149128 -0.0554367825
0.0261452086 0.0825004205 0.0530399643 -0.0356486104 0.159805551 -0.050218381 0.0386748649
0.0161237512 -0.199553549 -0.00854746625 -0.101044424 -0.0229961779 -0.00813006144
0.0891279057 0.0453495644 0.0712571293 0.0481933132 -0.0157592818 -0.00695582572 0.0791322291
0.0920549855 0.00497410679 0.113602638 0.0036532206 -0.0435978882 -0.00689982111 0.0769652352
-0.00459718518 0.0217252932 0.143729195 -0.0522813909 0.105618984 -0.308098584 0.034732759
-0.0791548416 0.113262162 0.0445248187 -0.0469382703 0.113484465 -0.0327243805 0.0387690999
-0.150979459 -0.0540240072 0.0484302938 -0.0291005038 0.0269556567 -0.0530160479 -0.0126461824
-0.109205574 -0.13643007 0.0807362199 -0.0859391317 0.200911731 0.129132226 -0.00263524777
0.134819865 -0.177603215 0.0957488939 -0.175146252 0.0237791613 0.0901057422 -0.251345098
-0.0119911851 -0.0901875943 -0.183942646 0.166764721 0.0911080837 -0.0902425796 0.0227358248
0.249350458 0.0420926288 -0.0677936077 0.171474978 0.00498214923 0.122488514 -0.052604273
0.0654327497 -0.0800616071 -0.147291631 0.0590445958 0.0257662572 -0.0073045902 0.0986508653
-0.00289387885 -0.0879160985 0.0842641816 -0.125275075 -0.0827407911 0.137463763 0.0800233781
0.14981465 -0.0575432591 -0.264302999 -0.0842661113 -0.0174455047 -0.0468718894 0.120601296
0.0201523826 -0.0173172615 0.173725203 -0.0507637449 -0.0579827353 0.108624719 -0.106889755
0.0074985018 -0.0833744705 0.151818648 0.152123839 -0.0427470133 -0.158282101 0.0507115424
-0.0261924639 0.0663803592 0.107514761 0.0494442284 0.0435445458 0.0874271914 -0.0842983276
0.161836594 -0.114457652 -0.318679631 -0.0018536048 0.0798300803 0.132050201 0.0347863063
-0.180196479 0.0449198633 -0.0871137232 -0.176184699 0.20524025 0.0273766648 0.0410129167
0.0551410913 0.303742021 -0.0583628453 0.0609261915 -0.222494841 0.15902631 -0.122445174
-0.161341846 0.138752222 0.113674194 0.00303231669 0.167336985 0.0179141276 0.0623563118
-0.0121791949 0.00271717855 -0.0267091412 0.0850642249 0.0427212827 -0.0630355775 0.35679704
0.0396829285 -0.0214524623 -0.28076455 -0.0324540846 -0.0933722034 -0.16396378 0.157952398
-0.165686697 -0.169119418 0.223646581 0.11203263 0.0979907364 -0.0112485569 -0.0597829483
0.0657034442 -0.130533487 -0.108987458 -0.118165322 0.194623441 0.105999544 0.116216689
-0.0475443825 -0.0743191093 -0.102012202 0.186192021 -0.123139516 -0.0312266108 0.0758345649
-0.206410915 0.000181988944 0.110857733 0.228564799 -0.000840788824 0.186570019 -0.0432091877
0.0455226041 0.204832077 -0.00480149407 0.220685691 0.0852221549 0.021901289 -0.174105898
-0.0187845305 0.100263044 0.0221228004 0.0174842142 0.070084475 0.0819161162 0.087280795
-0.0593351424 -0.159608468 -0.0998327434 0.169024125 -0.167483658 0.15302363 0.0951294675
-0.0280428603 0.0353031717 0.147191867 -0.121540926 0.134895116 -0.0450589992 0.149541125
0.0475743487 -0.024448242 0.0740233213 0.0760663152 0.0925629139 0.00989112072 -0.168842375
-0.405935347 0.142222956 -0.0163210277 0.135963857 0.077140376 0.205354676 0.00637841411
-0.0715405867 0.0582423955 0.14299044 -0.0348770954 -0.0391534455 -0.100611985 0.0618377365
-0.0892562047 0.173288718 -0.0618757047 0.139054954 -0.124644928 0.189240664 0.016981367
-0.0225425325 0.0595501289 0.0521842204 0.0783337802 0.113702409 -0.0304105971 -0.0361079872
-0.0771677494 0.140307233 -0.0126888761 -0.0364577733 -0.147061616 0.0941387042 0.0288053378
0.0444420315 0.0619809665 0.0834235474 0.0970899537 0.0273914728 -0.0111355158 0.15629065
-0.00564656686 0.0108954301 0.0294765048 0.0524106696 -0.0363918953 -0.00925886165
0.0900074616 0.148897454 0.0643621534 0.0297068227 -0.0525632277 0.0465986133 0.087212041
0.0335445888 -0.0820258707 0.19288598 -0.106499679 0.0254029743 -0.0428493954 -0.146850988
0.0287293475 0.0370265245 0.0365760401 -0.0330803618 -0.132712901 0.127174273 0.115104683
0.0990749002 0.00884574652 -0.0616381355 0.11763797 -0.0320214741 0.0238844696 0.0240088478
0.11516542 -0.11046607 0.0421345718 0.102407984 -0.0108956844 0.0399512872 0.108715095
-0.107029155 -0.12858732 -0.0320934542 -0.00163514691 -0.138611764 -0.119296655 0.118747272
0.00143653422 0.0502434745 0.0753870085 0.0200673938 0.100137055 0.0538262986 0.0341615304
-0.0753507093 -0.0213870592 -0.0247771703 0.0996058658 -0.0423736833 -0.15429534 0.0352180973
0.055797141 0.0526979789 0.0384428613 0.123755947 0.109390862 0.109880112 0.0306723192
-0.0129263485 0.097446993 -0.110682666 0.00646104757 -0.128623649 0.00140253908 0.0734299347
0.0158347692 -0.0818495154 -0.0224437006 -0.0304469112 0.148214236 -0.113718562 0.0350451767
-0.0970391408 0.0601857677 -0.114627503 -0.123451561 -0.0453806892 0.0069144303 0.181673154
-0.158121601 -0.042747207 -0.117857009 0.0267743152 0.00809566397 0.0501137748 -0.0499445647
0.101991221 -0.128360152 -0.143090919 0.0646012127 -0.0872046128 -0.0919784307 -0.0387094319
-0.0801673904 0.030165622 -0.0142453155 -0.0579437762 -0.0911186188 0.141716048 -0.0921735317
-0.109927364 -0.14040643 -0.0547398478 0.0664652586 0.0258343313 0.00828689896 0.0395826586
0.0243530981 -0.0362191573 0.142493472 0.229162633 0.0543904901 0.0033545706 0.0329639874
-0.133005768 0.0219609644 -0.0480281301 -0.0229701586 -0.108030327 0.136307508 0.0435745195
0.0106792971 0.0982304364 0.13821274 0.0183239337 0.0627658814 -0.190260157 0.0531275757
-0.139521033 0.00245561614 0.00982638914 -0.226151824 -0.0894422829 0.0292568281 0.089181006
-0.12200617 0.190459043 -0.0459561348 0.203009859 0.146794856 -0.00447641918 0.123726495
0.0213228278 0.0213117301 0.0139221093 -0.102143295 -0.0113048125 0.106591351 -0.147925168
-0.044829838 -0.129814461 -0.0480192453 0.177663445 -0.0956013054 -0.0148982881 -0.0155074494
0.0846118778 -0.0557465516 0.096567519 0.0954144523 0.203864217 0.486698776 0.00231208908
-0.097274214 0.980256379 -0.15076907 0.299241781 -0.00326251634 -0.30120042 -0.0348816216
-0.380329818 -0.295743883 -0.0249596387 0.138996467 0.216527849 -0.224280506 0.367657483
-0.303731859 0.0996179283 0.416931987 0.665211916 -0.10714443 -0.126548484 0.251631409
-0.0354668833 -0.146254867 -0.110763922 -0.0317588821 0.197173327 -0.300240278 0.340476394
-0.0465567037 -0.0945719779 -0.344679862 0.294824153 -0.298406184 -0.488629937 -0.131657824
-0.16118595 0.454088479 0.213211462 0.115885429 0.120882228 -0.316427171 0.19452101
-0.524928689 0.190202162 -0.251058877 -0.0817916244 0.0711172745 -0.00943467952 -0.0716080368
0.732457936 -0.092539303 -0.707330048 0.102323301 -0.0792610198 -0.0107683642 -0.26522705
0.253665417 0.597497165 -0.459906667 0.188484833 -0.383799583 0.154882818 0.226136848
0.264684439 0.0717207417 0.516722023 -0.0412227623 0.284801692 -0.0153766647 0.156210586
0.0527139083 -0.25405708 0.0576239601 -0.223549783 0.106683567 -0.0375195742 0.121907927
0.0630532503 0.0250522792 0.307767898 -0.0721479654 0.286860019 0.102002934 0.0974250808
-0.176071957 0.0965803415 -0.0495542586 -0.0371126756 -0.00836122688 -0.0247431342
-0.102413364 -0.0684669167 0.0657492206 -0.145993635 -0.0677893832 0.384408772 0.00333153293
-0.196500733 0.0807678849 0.0379309729 0.155501246 -0.0293730646 -0.0705232546 -0.171585605
0.197675064 0.0329169035 0.220182389 -0.0216356348 0.0112991557 -0.0749644712 0.0272893347
-0.280097157 -0.0406513512 0.387994319 0.0669957623 0.111797437 -0.0548077933 0.156121224
0.0372289084 0.011853925 0.174823523 0.383945435 -0.23776032 -0.00628860528 0.222897694
0.169500574 -0.288106948 0.395985037 -0.0555808321 -0.0941521898 -0.0267337114 0.265874207
0.189922854 0.204545632 0.184001893 0.199352652 0.152429968 -0.147014752 0.145602018
0.271196455 -0.0429889224 0.0452725701 0.131129861 0.174178347 0.656377733 -0.126644284
0.252372772 -0.123404689 0.108131878 0.110885531 -0.0192224812 -0.116111144 0.286075681
-0.0974364951 -0.148645833 0.539016366 0.168895334 -0.128787443 -0.135839313 0.169133395
0.275024474 0.214836463 0.0368445925 0.0975769535 -0.176703453 0.261386573 0.179913029
0.203941405 -0.0676427335 -0.137139633 0.0582312346 0.0956418142 0.19120422 0.15289326
0.0162358768 -0.246657118 -0.304288685 -0.164272577 0.0684458539 -0.286659569 0.14893806
0.168074802 0.137235746 0.0998984575 -0.102068543 -0.439858913 0.00867254473 0.237143353
-0.0707585439 -0.0363515206 0.10556981 -0.146893218 -0.0757630244 -0.0210217349 0.0782193244
-0.0033075558 -0.114015199 -0.0581542961 -0.0293800961 0.124378681 0.0136620896 0.172220692
0.0544184521 0.0735887066 0.0643642619 -0.07311479 -0.16191408 0.0209401082 -0.10238751
0.20084776 0.114363581 0.154039264 -0.110544138 -0.147610515 0.129904807 0.0648878142
-0.0112757431 -0.0172802098 0.106033996 -0.118057393 -0.0979355052 -0.0715030953 -0.142714649
-0.151737407 0.0685661733 0.0948262438 0.156290606 -0.109409124 0.133754253 0.0132373786
0.0488744825 -0.0367543511 0.0767504573 0.120240323 0.0544686764 -0.119790874 -0.0267348718
-0.0776687786 0.131113082 0.127422348 0.0403004102 0.0887962133 -0.0801681355 0.0332034752
0.0993096456 0.0751768425 0.0486209281 0.103747234 0.00312565919 -0.0475884825 0.163288295
-0.0606710203 0.157263637 -0.0208235793 0.0155911855 0.0695580542 -0.00613318477 -0.0529732406
0.0116468631 0.113739409 0.0824917108 0.152308494 -0.0269030146 -0.0523650162 -0.0191168115
0.111292139 -0.1264285 -0.0662746578 -0.0317426696 -0.0221120566 -0.0146791469 -0.173019916
-0.0577632189 -0.0139937168 -0.0726875141 -0.0566646308 -0.0355582535 -0.134083495
-0.0159543362 -0.0957161188 -0.0542648397 0.0568989478 -0.112946324 -0.0562588237
-0.0942596868 -0.0787169114 -0.28887561 -0.0970764756 0.0250226986 0.0420548208 -0.127656057
-0.0253278986 -0.0102905817 -0.184644371 0.0955663323 0.144522592 0.0215889513 0.125320122
0.313754946 -0.188113317 -0.0749539956 -0.0625794306 -0.0862929448 -0.1088176 -0.267885566
0.0402986519 0.0191284325 0.0180609431 0.0185393058 0.165096998 0.0314972401 -0.114752918
-0.14167279 0.0601858534 -0.0330237523 -0.0471244454 -0.182454184 0.10305205 0.0467517674
-0.0162693728 -0.0642400682 0.129634321 0.000540936715 -0.345981568 0.089925833 -0.139269218
0.0347947478 -0.0927590579 0.0404692255 0.0213192962 0.0804861113 0.163468212 -0.0944656283
0.0387535542 -0.189830497 0.0503883809 -0.158696085 -0.152199775 -0.187017724 -0.130310521
0.0473211557 -0.045764897 0.00726116681 0.0548188612 0.0960585773 -0.0878421739 -0.0271235425
-0.0502736866 -0.050096646 -0.13787584 -0.0802793577 -0.323965758 0.100206979 -0.0934851244
0.0270687193 -0.0786941051 0.11758329 0.151130617 -0.0207103249 -0.0546417385 0.276594341
-0.0428960882 -0.131040141 -0.137807459 -0.15121156 -0.0583791956 -0.191902429 -0.0168197453
0.206717849 -0.0499986336 -0.249650747 0.231614769 0.0843552276 0.131129354 -0.0810014084
0.0948731899 0.139646932 -0.0417092405 0.0931260809 0.183237582 -0.576715827 -0.0673705563
0.00778623205 -0.0304499567 0.183589682 -0.0753965825 -0.121885724 -0.174565181 -0.0533177331
-0.0742618814 -0.140875563 0.135147423 0.0950858667 -0.0033425272 0.0215751696 -0.0612721369
0.133440375 -0.0314269215 0.0649883822 0.0877775922 -0.207347468 0.0715520754 -0.0306981523
-0.0655041933 0.105677575 -0.0891203508 -0.0506449044 0.0854979306 -0.0242067147 0.146054819
0.0484976955 -0.250446886 -0.196292043 -0.0839543343 -0.385026157 -0.0660063997 0.0197493006
-0.0419880711 -0.0725385919 0.0891309381 -0.0292068925 -0.120206177 0.0300475862 0.27214852
-0.197724402 0.0868762657 -0.147393286 0.0975551978 -0.198444143 -0.0563078858 0.0119618215
-0.19679369 0.0880034342 0.0517354943 0.052385699 0.22489278 0.135503456 -0.0727030411
-0.0738085434 0.0801023915 -0.177010387 0.132827923 0.0560978875 -0.0493932068 0.732252717
-0.0268654339 0.381350368 -0.133766517 0.158660814 -0.214020252 0.106168091 -0.518715501
0.0314138122 0.0752520412 -0.209950253 -0.171603456 -0.0721471682 -0.227908343 -0.24814789
-0.200873867 0.25339517 -0.199728534 -0.259538144 0.456317097 -0.300294578 -0.0680192113
-0.0983504802 0.189912394 -0.0185339209 -0.0372701026 0.0221603271 -0.0304542985 -0.0342833661
0.069245778 0.305211842 -0.322454065 0.704965889 0.228028759 -0.323085636 -0.251835674
0.0235430058 0.20021674 -0.130943343 0.178602472 -0.3461923 -0.151853561 -0.217833027
0.241741568 0.441950172 -0.179186508 0.198427245 -0.180462509 0.213794872 0.0396180525
0.187985569 0.233218431 0.179968879 -0.433639854 0.41310975 0.289446294 0.125766665
0.0790204853 0.0323106609 0.135325968 0.329063118 0.000832949881 -0.231275782 -0.266524345
-0.0718679652 -0.00742325326 0.152810514 0.156589344 0.0405436605 0.186907113 0.0906795859
0.239116624 -0.140518025 0.0465976223 0.100985095 -0.0452768579 -0.016748175 -0.0571917146
0.022586219 0.0981833637 0.097112909 0.144029871 0.138388336 0.0827208385 0.0262302998
0.183656842 0.0859615132 0.164253935 0.00599508919 0.000183098688 0.0217030682 -0.194502816
0.0789471418 0.207428247 -0.120036677 0.0130939251 0.0993020833 0.114335924 -0.0115401242
-0.00142384577 -0.155040592 -0.0581280328 -0.121439584 0.0639390573 0.108354799 -0.0755978227
0.0399870016 -0.0594267435 0.0995315239 0.0776994303 -0.100885086 -0.117175601 -0.0928402692
-0.00862282142 0.185607672 0.212207794 -0.119322382 0.0632589683 0.0950885788 -0.00731549039
-0.136252806 0.0379646793 0.0123336306 0.025325086 0.00585810514 0.0840030536 0.0923523009
0.141646922 -0.0772290751 -0.0430871882 -0.129803106 0.204816237 -0.0123478817 0.00708407816
-0.0703898966 0.042628292 0.0561840311 -0.115547813 0.096610181 -0.0495473929 -0.0237055141
-0.117330469 0.0240647178 0.257530272 -0.084067978 0.112157792 -0.154362917 0.124830037
0.201269686 -0.115797497 0.0261549968 0.0908389837 -0.0406299829 -0.0291714631 -0.00775702856
0.0568497293 0.209314585 -0.0481784754 0.0933759958 0.0817735344 0.114575252 0.0229103509
-0.191340864 0.22128883 -0.179923385 -0.0750129521 0.23974061 -0.0309840329 -0.12891607
0.142732859 0.133419529 0.0552378371 0.0930269435 0.0211559962 0.125438929 -0.0801894963
-0.0774557739 -0.00838286337 -0.00190512405 -0.0564654022 -0.0379182473 -0.0435801111
-0.0230764914 0.15955767 0.215646788 -0.0882844999 0.0817718208 -0.162674665 0.047543887
-0.159640834 -0.0988906994 0.225737229 0.182793558 -0.151168182 0.481967956 -0.114021271
-0.113540024 -0.0768497437 0.0013041643 0.314994395 0.154228777 0.0667475164 0.152135447
-0.354977548 -0.512404442 -0.272700429 0.185669035 -0.0656776279 0.0475227758 -0.114636064
-0.389052123 0.391599149 0.226610705 -0.0748689175 0.00712107541 -0.170348063 0.0480037443
0.110380806 0.1183827 0.0253534894 -0.0605739951 0.0848589242 -0.0640867725 0.104563758
0.149222195 0.0507923253 0.390657902 0.0822064653 -0.0265005697 0.182696968 -0.121783137
-0.0942145884 0.169361576 -0.0889561996 -0.0661605075 -0.226959601 0.337195754 -0.253365636
0.234498665 -0.220412776 -0.087005794 -0.0383063257 0.125717521 0.0184995104 0.0310435817
-0.0466535091 -0.0241820291 -0.226175651 0.109638706 0.426072776 -0.0516069233 0.101704307
0.681347311 0.0316244252 -0.321911782 0.144486696 -0.04599832 0.0622819997 0.145178407
-0.000214292289 -0.144002065 0.0710128695 -0.0626543537 -0.317760497 0.0927334055 0.0845434591
-0.100077786 -0.0358611494 -0.168657824 0.0360391475 -0.0005433365 0.0908208564 0.0730565637
0.143621549 -0.167888001 0.00985350087 -0.08768484 -0.0311877485 -0.0577976592 -0.0593834482
-0.0165259056 -0.0670637414 0.0139625873 0.149241596 0.0251849573 -0.0961281955 -0.00868716836
0.0183338523 -0.127813503 -0.0717278048 -0.192631483 -0.0119833574 0.0273395441 0.17896837
0.161002919 0.0170002431 0.10501866 -0.0283502806 0.00373305357 0.180065662 0.0337698981
-0.103469104 -0.172623575 -0.127600491 -0.0286347922 -0.0155362347 -0.0516553298 -0.0331856199
0.0596164539 -0.0391000919 -0.106261536 0.146102056 0.0410260148 0.292619139 0.102199629
0.0272909794 0.162774563 0.0927960351 -0.0331569426 0.159121796 0.200893015 0.0866914019
0.0342393965 0.111099243 0.107716642 -0.0647219121 -0.0775836855 0.030233331 0.0427380912
-0.0617295243 -0.196365297 -0.183106646 -0.172110781 0.115847781 0.137114137 0.0845301077
-0.205189526 -0.0269407947 0.0120469686 -0.0395644382 -0.0340464935 -0.0332547389
-0.0786772594 0.0341878906 0.146138564 0.17852512 -0.156703785 0.0485216789 0.232220024
-0.00113857642 -0.0200097375 -0.0163405407 -0.154243112 0.083226651 -0.0875085443
-0.0228560269 -0.0717377514 -0.120614856 0.00922136009 0.0244942307 -0.153970018 0.047990799
0.0848002657 0.0620022863 -0.226481065 0.0827878416 0.0374259427 0.12834169 -0.01401731
-0.116684929 -0.123875871 0.0606742799 0.0205266532 0.128300563 -0.0481771305 -0.0166475214
0.0183134954 -0.101654425 0.0981750488 0.065861471 0.0953467712 0.0493917502 0.0996303707
-0.000963344763 0.138027549 -0.0927663371 0.00583156338 -0.140414298 0.0292312372 -0.375919819
0.0497810468 -0.272760928 -0.18995133 0.212071359 -0.119600408 0.16277805 0.176011443
0.273890346 0.020913573 -0.145251557 -0.00260864291 -0.0995642543 -0.0169811621 0.0492840819
-0.337943405 -0.170634165 0.0723075718 0.0528272092 -0.131713405 -0.0438339859 0.244107842
-0.305422306 -0.154167548 0.130943507 -0.0334868617 -0.222412974 0.0101093296 -0.00506305462
-0.204942197 -0.198862746 0.300145149 0.362186849 -0.0889283419 0.275200874 0.016570922
-0.174869999 -0.22633329 -0.0415121652 -0.0892631486 0.227746338 -0.0219160356 -0.0634040833
0.0386594608 0.188815489 0.169700459 0.183576792 -0.161562324 -0.34410122 0.234703287
-0.0832805783 -0.0889295936 0.169753268 0.0469694324 0.154279664 0.206211314 -0.337437332
0.272230893 -0.209232703 -0.00452306727 0.0171398278 -0.0174149908 0.154552668 -0.0534842014
0.00816613063 -0.0470330529 -0.145542175 -0.0071558021 0.146512851 -0.176588356 0.0948044285
0.0911263674 0.0073392964 -0.15026325 0.105715297 -0.070777379 0.0999777168 -0.0170584917
-0.081440039 -0.174935251 -0.108219206 -0.0819039792 -0.0616660565 0.141860291 -0.112884969
0.0149993133 0.000334930606 -0.0897090957 0.170623362 0.0319263488 -0.226722047 -0.0919890851
0.0890813321 -0.0294188056 -0.0357645005 0.0311583988 -0.0333929695 0.0271185301 -0.0799612701
-0.237746999 0.0986940041 -0.136808723 -0.0292498115 -0.252528638 0.062010482 -0.0423099287
-0.101224199 -0.0653687492 0.118728586 -0.0303015485 0.0871786773 -0.0901538879 -0.153097019
0.050741598 0.00413116906 -0.053908214 0.0239092726 0.151107445 0.133361012 0.208730355
-0.261067867 0.091223225 -0.137002438 0.0389139019 0.206841037 -0.147553742 0.150776088
0.00128447392 -0.0192024615 0.0695507154 0.130427077 0.112067781 -0.0396307483 0.21490021
0.0233118776 0.137632817 0.166098356 -0.151343852 0.162833869 0.0554468744 -0.0281813275
0.0372785665 -0.0281837825 0.145377129 -0.146635219 0.167985603 -0.110798106 -0.169613972
0.133152172 0.108210571 0.0713620409 0.129730508 -0.100558035 0.117677085 0.337378174
0.108719707 -0.0201644171 -0.0416046269 0.0968818888 0.0760017782 0.141191065 -0.0304246582
0.125272557 0.100862235 -0.00806494057 -0.00967574678 0.0401364118 0.0348577164 -0.16076532
-0.163696647 0.0968339071 0.22557193 0.0130033353 0.109936386 -0.145763874 0.125357732
-0.139548704 -0.0301006455 0.0295973476 -0.0359949879 -0.0172253326 0.0327785648 -0.0247685444
0.0415918753 -0.246991843 0.0261093732 0.0439637005
""",
    ),
    _tensor(
        (64,),
        """
0.0793621987 -0.0587555133 0.00682663638 -0.000641648076 0.0447567888 -0.0292119924
0.122391388 -0.0676425248 -0.00290925708 -0.0677545443 0.110782109 -0.138521805 0.0747578517
-0.0861384496 -0.0855247155 -0.125064 0.0764362663 -0.0419163145 -0.103232175 -0.152919397
-0.0378806032 -0.0688320994 -0.0819202438 0.0904403552 0.122131608 0.0876269639 0.105126008
-0.0484570824 -0.0539209098 0.0898948386 -0.0558308847 -0.0743763298 0.0340627581
-0.0216370635 0.165132955 -0.101393789 0.052259095 0.140602067 0.17235142 0.121605575
0.0942157283 0.0895453691 0.132604301 0.098462373 0.00647805072 0.101479761 -0.00499236537
0.146160915 0.000365491607 -0.0129978983 0.156624347 0.0992189869 0.128330961 -0.0180729721
0.0764605328 0.178985268 0.129672423 -0.135431379 -0.0784643665 -0.0410329998 -0.0553341582
0.0411691554 -0.146206215 -0.0731187761
""",
    ),
    _tensor(
        (64, 32),
        """
-0.416459024 0.395056576 0.35482955 0.396447331 -0.371450335 0.667802215 -0.495339155
-0.38209039 -0.4718436 -0.44212687 0.490013421 0.461962163 0.582539737 -0.452610582
-0.362250537 0.437650293 0.573949218 0.457637995 0.543564856 0.625195324 0.389303356
0.530795515 -0.419239789 0.386415809 0.501389802 0.398753643 0.613823533 0.497085422
-0.0671207309 0.542710781 -0.0388048738 0.371585518 0.143967569 0.00732618198 0.100578703
0.0389464349 0.0728908852 0.059756577 0.160208285 -0.0539955124 0.184354469 -0.0242501535
0.105655186 -0.0410749875 0.107204363 0.00636289688 0.216222093 0.073346965 0.140994057
-0.0410850607 -0.0779281706 -0.233459905 -0.0484407768 0.101908058 0.071150966 -0.0720066726
-0.0581023172 -0.114372119 -0.00108414784 0.0804465935 -0.0897418708 0.0398957729
-0.0692020953 0.0921597779 -0.396505028 0.358768284 0.318303049 0.347350329 -0.245531365
0.355687648 -0.249031201 -0.264121234 -0.358896166 -0.376716524 0.318922698 0.26740253
0.245086402 -0.423222482 -0.448894471 0.433538437 0.269976705 0.260420591 0.233498618
0.199391931 0.451404631 0.312473804 -0.423195004 0.477961153 0.275634706 0.377284229
0.521490335 0.45113939 -0.0218690578 0.530863166 -0.0378745198 0.243844032 0.128502011
-0.174369723 -0.131716654 -0.15030548 0.138315871 -0.252671838 0.238418087 0.0631786287
0.065121159 0.208751857 -0.00963805988 -0.129267365 -0.185632661 0.272619843 0.190602228
-0.0727122128 -0.186320677 -0.175427124 0.0396282896 -0.00201178505 -0.121289723 -0.0899888128
0.194505349 -0.224534735 -0.159685388 -0.00705489144 -0.221661523 -0.0974945724 -0.0151969586
-0.298227489 0.11493361 -0.201060265 -0.00400977163 0.136375904 0.114867978 -0.0101056332
-0.0339046493 0.0756420568 -0.0309074651 -0.0137520637 0.0389155224 0.0388824269 -0.0727280825
0.0809822381 0.0917896554 -0.0744616985 -0.080047667 0.147320196 0.0622183941 0.0974934772
-0.0205176491 0.00698761223 0.108472407 0.100586414 0.0205689874 0.0261580218 0.0212255493
-0.0593125895 -0.0243153889 0.0833940431 -0.122289963 -0.0603162386 -0.000772845931
0.104255117 0.0544137508 0.0363313705 -0.0522980317 0.129484773 0.0805275887 0.105518997
0.0613911487 0.123104297 0.0923620164 0.0510321893 0.0168402549 -0.00522998394 0.104328349
0.189270601 0.143006504 0.0663174987 0.0472337417 0.171643943 -0.0154065862 0.0195654687
0.016571939 -0.0791827217 0.099340722 -0.00574763166 0.082484588 0.110697411 0.158438519
0.0936282054 -0.0251934659 0.176922679 -0.0943668187 0.0157288555 -0.0252289306 0.0925089791
-0.0609195381 -0.00916370843 0.0353827067 0.0963512585 -0.09547019 0.109614722 0.0739670396
-0.0556806326 0.0766559541 0.0329064876 0.0138351712 -0.0586340018 0.0401979201 -0.0505230725
0.105387397 -0.114349484 -0.0595893823 0.0406952351 -0.132233322 0.100427434 -0.0270369742
0.0871324614 -0.0503946692 -0.00815442391 -0.0516171865 -0.0266228467 -0.0721720904
-0.0245503038 -0.0164300501 -0.0133368941 0.336003691 -0.0853224546 -0.250403196 -0.231801137
0.500678301 0.146830156 0.352096021 0.133171335 0.47055158 0.411470681 -0.126989171
-0.118502371 -0.257689953 0.462660402 0.465752989 -0.166792825 -0.263087183 0.0690277368
-0.248718053 -0.0657562762 -0.083622843 -0.206675813 0.391174555 -0.241754368 -0.125226751
-0.0685363784 0.120311856 -0.175075889 0.0131799225 0.0947810188 0.0492645502 -0.20241718
0.0774689913 -0.0585278496 -0.042072501 -0.0284448564 -0.0165270865 -0.213263571
-0.00389996753 0.140169814 0.162758499 0.082228452 -0.114765011 0.0590030327 -0.105597742
0.116837807 0.105311535 0.00212183222 -0.0276876148 -0.194125503 0.00124951487 0.088581942
-0.101220883 -0.0811750591 0.000771478284 0.00334497332 0.0592596345 -0.137237772
-0.0998789072 -0.118895493 -0.0781896189 0.00435701618 -0.119004592 -0.0648770928 0.0625116751
0.0780061036 0.0423293151 0.187023595 0.0648577064 -0.126734018 -0.0436714739 -0.0790619552
0.0309971608 -0.0452602208 0.0640060008 0.098248519 0.159379587 -0.0589257479 -0.141180173
0.138460115 0.147416338 0.0832455754 0.116110399 0.178298712 -0.0295759626 0.128715441
-0.00702945516 0.099427633 0.0232061893 -0.0569524132 -0.0452352762 0.123715371 0.0498180799
-0.0124135874 -0.0358120948 0.0263663214 0.0946236998 0.0600421019 -0.00107295008 0.093533054
0.0338742994 -0.0495990738 0.150106117 -0.0709875152 0.0950568318 0.0246941466 0.0163969379
0.118840948 0.11876291 0.0805768371 0.180014506 0.0450707749 -0.0491463393 0.0217117947
0.0663371235 0.134463713 0.0424722508 0.0284773 0.129824445 0.113431446 -0.0711640641
0.0181631409 0.0261866488 -0.0579914115 0.0233504958 -0.0831974447 -0.0961058289 0.104194887
-0.0676953271 0.199681103 0.109468222 0.033415556 -0.0251635443 0.0608047657 -0.0807773843
-0.118202589 -0.0209255815 -0.138025865 0.190527141 0.213196799 0.0916154906 -0.122330293
-0.0145614212 0.0255199689 0.158381537 0.0146648614 0.211493641 -0.151726186 0.0914003178
0.0607726425 -0.052327536 0.149049297 0.165086374 0.0505733341 -0.115612969 0.123126358
0.000809161167 -0.256126702 0.099748686 0.208277568 -0.00848607998 0.166517615 0.349382401
0.137258783 -0.0877937824 -0.0512053035 -0.169176966 -0.070748806 -0.0099474024 -0.115659304
0.146970168 0.221775874 0.155577645 -0.108245328 0.053264644 0.301587701 0.309741497
0.0618399233 0.316692352 0.11457251 0.283555955 0.201123089 -0.0642814115 0.183453679
0.199644104 0.107596196 0.109256074 0.342669874 -0.0492428504 -0.226198599 -0.109665513
0.223496541 -0.113916919 0.0930411294 -0.000821830414 0.0362681299 0.0772674456 0.142639741
-0.0554991029 -0.0108949188 0.0750853568 0.0358056948 0.199315995 0.159039035 0.0268662199
-0.103737861 -0.0642416775 0.126555189 0.214136392 0.0795120001 0.228661299 0.0304908659
0.05324791 0.0792504922 0.0276222937 0.236226901 0.18540892 0.0588773564 0.0929244235
0.0562848672 0.0111391181 0.0496752784 0.0116183832 0.21509032 0.130975664 -0.0656813309
-0.0789493397 0.0603602603 0.173760146 0.171157986 0.129468203 -0.0199375954 -0.0107444311
0.0759862363 -0.121405341 0.0856711566 0.115767643 0.00554999989 0.0132723432 0.093063198
-0.118118271 -0.0988674313 -0.0101607554 -0.0320832804 -0.0638401806 0.0299391076
-0.0120725827 -0.147956014 0.00824333169 -0.0585062802 0.106131174 -0.146599427 0.0376766436
0.180975765 -0.020981133 0.0550600924 0.141104892 -0.231278613 -0.0899932086 -0.206179991
0.0873733461 -0.0627875179 0.19454442 0.142741248 0.283744574 0.180406362 -0.166676432
-0.204566613 -0.199822977 0.195190951 0.0984364003 -0.192188516 -0.0568924136 -0.0586470291
0.0117390025 -0.181495756 -0.0176685564 -0.0336578488 0.259393692 -0.00265354244 -0.0946139023
-0.161390513 -0.255886942 -0.187920064 0.00330754905 -0.260502636 -0.0723758787 -0.232181698
-0.0549373478 0.065650709 0.0589630045 -0.0307306852 0.118601434 -0.205295309 -0.0436699949
0.0023137005 -0.00600936543 -0.0269027352 0.063982144 0.164387286 0.025722241 0.116094604
0.120961078 -0.0162868109 0.112315074 0.046887733 0.0796889663 0.0553849041 0.0731459484
-0.0258193668 0.0873098448 -0.0584420636 0.120142251 0.0942021459 -0.181867003 0.160050616
0.00933855213 -0.103992686 -0.0262743086 0.135463372 0.160977483 0.11160557 0.0740770698
0.0783083066 0.0693974644 0.0699600801 0.125610039 -0.0240977369 0.0476466492 0.129931599
0.0251115896 0.0156716965 -0.00326891197 0.0112081803 0.000289823656 -0.0394462384
0.0397878289 0.169926733 -0.112742089 -0.149402559 0.00115460157 0.00790566392 0.12638405
-0.0350394398 -0.0844369084 0.0679089054 0.112130903 -0.0100880396 0.0718309656 0.196760029
0.123590067 -0.0840077251 -0.0215453263 0.208484903 0.161079064 0.00749592716 -0.0786631778
0.0302848741 -0.122357115 -0.164157435 -0.149079099 -0.0290264506 0.183839038 0.0564374514
0.0217643604 -0.179014117 -0.137128353 0.120901257 0.0627292022 0.0973621011 0.122727767
0.125413254 0.061971914 0.0658208057 -0.195446387 0.0356459394 0.00291049341 0.0805242583
0.0301197767 -0.0129338186 0.0547170341 -0.219487131 0.0880091488 0.203184649 -0.264058381
0.196792766 0.293470085 0.345740825 -0.314861894 0.274222732 -0.14895317 -0.235118642
-0.168902382 -0.379155129 0.135047153 0.155042753 0.114443272 -0.162827983 -0.342296064
0.298350811 0.359584153 0.40386489 0.262054056 0.00553798303 0.292397588 0.235307366
-0.16565457 0.15156351 0.18585825 0.183102876 0.300232351 0.19002226 -0.0146251358 0.334712118
-0.0511590689 0.353900582 0.540167093 -0.403138608 -0.315143853 -0.478053153 0.621917665
-0.362429887 0.495107442 0.386563003 0.673594415 0.684686184 -0.335353494 -0.336770147
-0.339065045 0.627559841 0.683416724 -0.421171457 -0.463086069 -0.301700741 -0.295963019
-0.0512328111 -0.268625826 -0.38542363 0.675695956 -0.307893604 -0.329057246 -0.249023318
-0.449514121 -0.282447577 -0.0732184425 -0.625234604 0.0246147811 -0.474286675 0.175542831
0.116858311 -0.017984217 0.0711371675 0.195701882 0.210014462 -0.0124458736 0.184067696
0.0292675029 0.0239257142 -0.0282684565 0.153944343 0.111701541 0.145205989 0.0901359916
0.0974069983 0.0703591481 0.206856042 -0.0293552838 0.0295172706 0.228453532 -0.0290249232
0.133599594 0.0943541899 0.191181332 0.121493749 0.130908102 0.1834075 0.0105301617
0.312177956 -0.0554005057 0.0665257871 0.0383272544 0.0863577724 0.0241571646 -0.028158538
0.0212346092 -0.23990199 0.0370887592 -0.0896587148 0.11634922 0.193338528 0.0754723921
-0.0203560051 -0.0699807107 0.00256938091 0.21729055 -0.0973123461 0.012788577 -0.0967450961
0.087241292 0.00267695542 -0.148433432 0.110785611 0.0252814982 0.0915995091 -0.0189712923
0.00573882135 -0.307481974 -0.123453677 -0.117568284 -0.0934698358 0.096261546 0.0481946953
-0.0910317823 0.00146567542 0.169900626 -0.0288646482 -0.107968546 -0.00239921268
-0.0613380894 0.204340547 -0.048640918 0.0149400085 -0.0776936188 0.159897506 0.064330183
-0.0611336865 -0.10502471 0.0995376557 -0.0306371264 0.0458454676 0.0409691259 -0.00381045346
0.10885828 0.0689095929 0.0474474467 0.131598175 0.0014247389 0.0215161592 -0.105212085
-0.0798238814 0.0550859459 -0.0459749922 -0.0870547891 0.173469231 0.123709686 0.0148600675
-0.132626235 -0.0612819307 0.172183037 -0.0181658193 0.0634630993 -0.0315528922 0.162243173
0.100490287 -0.145053819 -0.028575141 0.0665098503 0.143749267 0.0720146 0.0524999052
0.0453332439 -0.189092308 -0.0439037457 -0.102064498 0.0625934377 -0.00724788662 0.0493646488
-0.111517996 -0.112741917 -0.00798575394 -0.114085965 -0.0871306211 -0.0684647635
-0.0887099579 0.0160558224 -0.066061914 -0.0172358174 0.0797172189 -0.050166253 -0.0915091485
0.139925614 -0.0277153086 -0.0121585233 0.0513956808 0.107500948 0.177406132 0.0724144801
0.0312325601 0.106382579 0.0695259124 -0.00770242093 -0.064170979 0.0281760283 -0.0720229074
0.0111154066 -0.036926847 0.0126487026 -0.0908946618 0.182596907 0.0767822042 -0.0328339823
-0.116985463 0.00529542426 0.0795908943 0.0192189608 -0.0576335527 -0.0538082421 0.0224311519
0.132947087 0.0294213966 0.16420804 0.128850415 2.60891247e-05 -0.0568181425 0.0359531157
0.10597831 0.0244240128 0.070620805 0.159850106 0.0392597541 0.110690124 0.0274872873
0.0796410888 0.126813278 0.0833303705 -0.0296815839 0.11479599 0.14217025 0.0983297974
0.186957434 0.00475561153 -0.0629053786 0.0318905078 0.0476237126 -0.1895224 0.155054137
-0.00769151188 -0.121931501 -0.0971050411 0.0854133293 0.154421225 -0.0436299108 -0.141771585
0.0390861221 0.116961062 -0.0125553347 0.128575355 0.0660913661 0.113770105 0.0829105154
-0.053989239 -0.160651773 -0.125242755 0.147205606 0.132424727 -0.143334314 -0.0504369773
-0.138585344 -0.0663695335 -0.119002752 -0.129320055 -0.0602225885 0.171585098 -0.0327404402
-0.0490901917 -0.22676532 -0.0867983103 -0.0242257491 -0.0565495156 -0.267194062 -0.0859909058
-0.169650555 0.145499885 -0.159989715 -0.00866413023 -0.0915715545 0.200646132 -0.222720295
0.128627047 -0.0278836805 0.185259968 0.108449005 -0.00320852315 0.0476215258 -0.0648559555
0.246662095 0.182953715 -0.102951646 -0.105960026 -0.0874872878 -0.00786171015 -0.0986874849
-0.174963057 0.044911202 0.244024411 0.00377828232 -0.0202686954 -0.103892416 -0.114435941
-0.15462485 0.017586235 -0.0301299691 0.0824196339 -0.0180138946 -0.0520709865 0.145544201
0.202884406 0.158641204 -0.0305717625 0.106104359 0.0199836958 0.0934694111 -0.075371705
0.0518286265 0.0223242603 0.0586977713 0.0306383613 0.0498682149 -0.0451736972 0.0943971127
0.0625546873 0.0971053317 0.139284045 0.155182257 0.201687127 -0.0214826316 -0.133950442
0.059468288 0.0797469318 0.155009046 0.0738143846 0.00838379748 -0.127972245 0.101531334
0.00842920691 0.153940275 0.0322204977 0.128673047 -0.037084505 0.0737660006 0.0477177016
-0.100042284 -0.0235199798 0.0213991757 0.0201890599 0.0410877205 0.130792394 0.0998649821
0.0921754837 0.0531791486 -0.111025296 -0.0461680032 0.0392348208 -0.160628572 -0.0479756631
0.0631394535 -0.083194077 -0.083190389 -0.0562258922 0.107877426 0.0284746848 0.0297210999
0.0308185983 0.0544687063 -0.101650797 -0.273508877 0.119703382 0.0211645644 0.67809236
-0.483230323 -0.377619445 -0.494370341 0.591224551 -0.447494984 0.436351687 0.432809651
0.586327195 0.652291358 -0.451800734 -0.38900882 -0.454497099 0.587194741 0.659880459
-0.46920836 -0.462232202 -0.381476283 -0.436617434 -0.0779728666 -0.346738577 -0.442490429
0.615515828 -0.457956195 -0.477267742 -0.381334096 -0.454123646 -0.350513786 0.135984987
-0.607777774 -0.0206149966 -0.313880295 -0.0715539232 0.307488084 0.261391222 0.266734749
-0.0396169759 -0.0964969844 -0.224084511 -0.180160239 -0.130216271 -0.0867213607 0.142563552
0.287740648 0.151741192 -0.266655177 -0.217719853 0.0998618975 0.307207912 0.211606026
0.239941016 0.221323505 0.187298834 0.204241022 -0.242263183 0.27023384 0.171314672
0.224368244 0.0832509324 0.234408706 0.0441278107 0.21948272 0.00951830298 0.178840071
-0.0317695737 0.115658991 0.0641735867 0.0724888816 -0.0136565864 0.0782578662 0.0823808089
0.0522338673 -0.0531915799 -0.0240314063 0.0893110707 0.0234503802 0.0542002954 0.0390488766
0.109531015 0.123589344 0.0700146854 0.147041798 -0.0298258625 0.0171780996 0.102729946
-0.0245253444 -0.0389540382 -0.0722738057 0.0211561397 -0.0373578854 0.0481567867
-0.0901151001 0.0827077478 -0.0993610248 -0.0651940405 -0.0591773801 0.322915584 -0.233908519
-0.262734175 -0.234269246 0.260249704 -0.244958311 0.455540359 0.348324537 0.444711775
0.433333129 -0.194316968 -0.233528316 -0.185725242 0.250071436 0.356498957 -0.278935313
-0.339854389 -0.275606722 -0.312715322 0.298548281 -0.406600803 -0.173931077 0.278184801
-0.374778807 -0.244717985 -0.367151707 -0.120702565 -0.225837111 0.0107299471 -0.424920559
0.109226495 -0.426354408 0.177815542 -0.175247401 -0.210776821 -0.20008567 0.299240232
-0.202983603 0.204243898 0.196328238 0.392354667 0.402990222 -0.0686447695 -0.190677762
-0.275103509 0.379377961 0.230138838 -0.12790966 -0.20576705 -0.110567115 -0.241643324
-0.0694710091 -0.23884207 -0.0513519645 0.411821455 -0.148558006 -0.0996308401 -0.0253673773
-0.0907733738 -0.321059018 -0.059643425 -0.214917347 0.0310479403 -0.173148677 -0.292957902
0.290934116 0.439650536 0.296688855 -0.275844723 -0.0992946029 -0.27779305 -0.292845845
-0.178027704 -0.289240241 0.395191103 0.347321212 0.463284582 -0.324728876 -0.317911834
0.392231286 0.355075985 0.147703305 0.235366151 0.282140553 0.17980288 0.403047502
-0.225441784 0.413204104 0.348096907 -0.0169886239 -0.199864954 0.380216539 -0.0155330673
-0.00188740483 0.0479454994 0.262055814 0.0523167178 0.00249921111 0.015298225 0.08792606
-0.0523364246 -0.233096659 -0.0799796283 0.032954324 0.0548963472 0.0614941008 0.122182295
-0.0682240874 0.0733706057 0.112904944 0.0565149486 0.123123772 -0.0968051627 -0.0454551838
0.135704175 -0.0678004846 0.00411442341 0.142790034 0.133151546 -0.0752997994 0.120460138
-0.097718738 -0.24945651 0.0955679417 -0.105443969 -0.115894496 -0.0191728324 0.0715366378
0.138246804 0.0115042012 0.00169484201 -0.10076759 0.0776998773 -0.0993328914 0.156216547
0.0961851552 0.123921067 0.163471386 -0.101797737 -0.0790239051 -0.014933981 0.115757361
-0.0338755697 -0.115643412 -0.121826008 -0.175089583 0.0150807267 -0.044400923 -0.137537971
-0.12416245 0.0353689604 0.0713572204 0.0761690438 -0.125325292 -0.154292926 0.00643198239
0.0657596067 0.00931589492 -0.00788909942 0.0490881838 0.0654591322 0.055576954 0.2287824
0.138970867 -0.0391958691 0.0800406188 0.0474895351 0.112960771 -0.0467280895 -0.151337251
0.0476288088 0.00501047028 -0.000663215236 -0.0484574921 0.0212222133 -0.0166852735
-0.00180860888 0.0776366368 0.167533532 0.056475047 0.056269601 0.227803484 -0.124722056
0.214712843 0.114311375 0.0369274579 0.0291689839 0.000427100167 -0.0979192853 -0.0547451861
-0.122862741 0.000126819024 0.162713617 0.0279130917 0.161750436 0.102998905 0.0150351571
0.126550347 0.0560209155 0.13729459 0.135342225 0.119237393 -0.050882984 0.0552118421
-0.0671613291 0.0374137126 0.104281284 0.135256529 0.131400928 -0.0100283306 5.81447566e-05
-0.040006496 -0.0404843427 -0.0278634597 0.107322238 0.079779163 0.0718702674 0.150119826
0.0952091068 0.0163750201 -0.0788659751 0.110602692 0.07467103 -0.0545219928 0.0363719948
-0.0727213323 -0.0869833082 0.0209849402 0.0593951009 -0.273694247 0.0496345535 0.0697634146
0.120736636 0.204527229 -0.0771545246 0.0968857259 -0.144629598 0.197554186 0.00384406419
-0.102396861 0.000124318613 -0.216015041 0.00636258023 -0.0732091963 -0.0457034707
0.0695555434 0.212902471 -0.0861148611 -0.000672306749 -0.182998538 -0.252423316 0.0318379402
-0.0920835137 -0.25170964 0.0844931901 -0.0866676345 -0.0163652543 0.0165203866 0.0713418648
-0.124322355 0.153827772 0.0360826105 0.174629837 -0.0399881154 0.194234148 0.0242269076
0.0125548309 -0.0918593556 -0.0960967392 0.0705836341 0.137271047 0.0571632423 0.0439927988
0.0633740947 0.0344764777 -0.0153482556 -0.00464832224 0.0662830845 0.132945463 0.100716211
-0.0623200797 0.100821972 -0.00930206012 -0.117140763 -0.0769598261 -0.0503250435
-0.0097316727 -0.0160889216 0.0120662311 -0.0071382937 -0.200209484 -0.0811942816 0.12138468
-0.319644094 -0.0305768698 0.145753965 0.11169599 0.0404066443 -0.00630558934 -0.151777834
-0.0270110983 0.142010048 0.140255094 -0.0817222223 -0.0339965262 -0.153132826 -0.050851211
-0.287876725 -0.161259323 -0.18181929 0.0133814532 -0.185567632 -0.157480389 -0.0943196341
-0.310377866 -0.108270876 -0.0447709188 -0.493730932 -0.0347312093 -0.151007444 -0.126825705
0.323715806 0.108974323 0.186808512 -0.169301048 0.0825091749 -0.364389658 -0.180515781
-0.163636997 -0.195409328 0.292395443 0.145656079 0.167230785 -0.153826341 -0.253795892
0.109460726 0.222329229 0.225558385 0.216938615 0.0776315629 0.163847893 0.178666815
-0.232887506 0.245804265 0.310979307 0.238928869 0.154255554 0.184927061 0.0195074864
0.495494992 0.0112843886 0.130976662 0.0224629827 0.139866486 0.178306162 0.10735666
0.0307847839 -0.00852029584 0.0897238553 0.0545283481 0.0827900767 0.11380966 0.110905178
0.157320395 0.177666083 -0.0478882007 0.118001044 -0.0364028327 0.0856770054 -0.0728407055
-0.0363510884 -0.0532125942 0.0170688238 0.173640296 -0.0671136007 0.144834548 0.12951614
0.0119883167 0.0580750629 0.0678392351 -0.102294192 0.0315668322 0.108108535 -0.00441485876
-0.0544893853 0.307553917 0.156730965 0.196451366 -0.10382165 0.254086316 -0.0211326182
-0.274706274 -0.0692519173 -0.0123631107 0.104131497 0.0855293721 0.247178435 -0.0372237675
-0.149671584 0.201384932 0.201111272 0.336759895 0.132971704 0.168684706 0.164650336
0.159440994 -0.200791433 0.212600484 0.284588397 0.158560649 0.205592975 0.228452995
0.0126686441 0.234898403 0.0140529722 0.136032075 0.131780192 0.0513131395 0.169768751
-0.0110107791 0.18114841 0.0469114073 0.104396872 -0.0913951397 0.0821402669 -0.0453856774
0.0225159712 -0.00747023476 0.0673092157 0.132294476 -0.0398300476 0.0986035988 -0.0629392043
-0.109139152 0.170727685 -0.285930693 -0.081873782 0.161377937 0.128525987 0.0925331339
0.0335931256 -0.0786053687 0.0247338321 0.0285498817 0.00121743919 0.0265817661 -0.11383453
0.132575661 -0.0277758688 0.0776939318 0.204275385 0.0561518036 -0.0960012078 0.0597757325
-0.0158219505 -0.143511802 -0.0843861401 -0.0428790264 0.116907269 0.0986573175 0.175181404
-0.0898232758 -0.0385207646 0.0847496465 0.0347204097 -0.0522717275 0.078784585 -0.0545053966
0.0869854391 0.116029181 -0.160824984 0.235411927 0.152695492 -0.0745570511 0.0166979656
0.189774662 -0.0571505651 0.127773508 -0.029365018 0.230347916 0.110707983 -0.0108137662
0.134689823 0.00350984698 0.0360466577 -0.00470007583 -0.0756540596 0.0224896111 0.0779514983
-0.0622350462 0.0505360812 0.114695542 -0.00315332343 0.0458383188 -0.0151364608 0.00549099594
0.195909277 0.0905446932 0.202088162 0.142025068 0.138714164 0.0504458621 -0.0862557068
-0.0352978706 0.0683003962 -0.0115033602 0.0425696969 0.187517315 -0.146413848 -0.111036949
-0.0564079285 0.145792738 0.00472957874 0.161433116 0.152606606 0.145834327 0.00325699593
-0.134731039 0.139263228 0.126668766 0.0319221653 -0.0781168118 0.0304362588 -0.0403826013
-0.035581734 0.0959594622 0.0267818663 -8.80618609e-05 -0.0586367883 -0.04054977 0.11625997
-0.00520152226 0.0738223642 0.14693211 0.116604336 0.115168512 0.176292911 0.0532422215
0.0208786726 0.151445314 0.0359773748 0.0574894138 0.0151669383 0.0209210794 -0.0355579145
0.091039367 0.16788891 0.118065722 -0.0207689591 0.0809483826 -0.0825132653 0.0673036501
-0.134082317 0.0849325135 0.125951514 0.0690589696 0.101771146 -0.0911694467 -0.117602497
0.157899767 0.0990964845 -0.000193537111 -0.027122464 0.0632753298 0.171774074 0.046653714
-0.0111285588 0.0822483823 -0.0471654683 0.171450585 0.170449227 0.102202229 -0.0118174423
0.135331467 -0.121192873 0.0782606825 0.0759628266 -0.11281728 -0.0943657234 -0.0732719973
0.173801273 -0.0287560727 -0.0085664792 0.197103485 0.0542157069 0.00819410291 -0.0742584765
-0.106258966 -0.14317672 0.185611576 0.0935958698 -0.0271310247 -0.0156627335 0.0450913496
-0.0273140501 -0.343558788 0.00583891477 -0.0959391519 0.0376398936 -0.0540392064 -0.174927354
0.0185109749 -0.336499006 -0.091704376 0.00321637816 -0.375110447 -0.0937915891 -0.159892991
0.0370309241 -0.0718860105 -0.0731196329 0.131936222 0.18625766 0.191522554 0.165349036
-0.0619623438 0.0285817273 0.186726645 0.0415427536 0.00122753426 0.0128997276 0.232797071
0.0903071389 -0.0563773327 0.124916688 0.129178032 0.0820618048 -0.284634471 0.17515634
0.00223346497 0.134583056 0.00468964083 0.0272503644 -0.00732307741 0.196769729 0.107599057
0.108381033 0.226498127 -0.105108887 0.121960573 0.011921213 -0.0707677901 0.0227190293
0.103232488 0.0128665781 -0.502078116 -0.0589200743 0.0292615872 0.0733514279 -0.0248130597
-0.0748282075 0.0136837978 -0.0284507945 -0.111055918 -0.127910301 0.0485433191 0.0449395552
0.042283427 0.053219758 0.0441075079 -0.0366703384 0.158049867 -0.0536283962 -0.0595915467
0.051003322 0.0655685216 -0.205148295 0.114441194 0.0596813224 -0.0504582785 0.0148972869
0.10281124 0.0443557873 -0.242127568 -0.0370601676 -0.104942098 0.141806647 -0.618409872
0.0933359936 0.195283353 0.0774976835 0.154687092 -0.0512446128 -0.174986795 -0.218830749
0.176217183 0.0424716882 -0.102087773 -0.09543363 -0.293848276 -0.125405401 -0.176896855
-0.297759742 -0.113188162 0.201135859 -0.0655664578 -0.047286965 -0.141559497 -0.596399665
-0.0991673246 -0.10118638 -0.732069135 0.0822986662 -0.207334176 0.18098262 0.0355041996
-0.152668297 -0.0473943874 0.0326009095 -0.27306208 0.19956328 0.173349813 0.00730403466
0.120401189 0.0412140116 -0.176222816 -0.147055477 0.24162221 0.0777833685 -0.0997952223
-0.172467262 -0.0233055279 -0.0664467514 0.145235494 -0.102170721 -0.110570617 0.227052495
-0.197047859 -0.0663041845 -0.164435551 -0.268083453 0.0108626354 -0.0123565132 -0.0122708287
-0.0963259935 -0.107028432 -0.263278991 0.136611313 0.240280479 0.303338945 -0.00782035384
-0.1190219 -0.28490591 -0.240957782 -0.155586198 -0.252274871 0.263626218 0.129861712
0.126367733 -0.246373013 -0.0922283456 0.316366374 0.256336957 0.0602742583 0.205424726
0.0690358132 0.249443382 0.282770693 -0.0711630955 0.0851333737 0.0882243067 0.261199027
-0.217596978 0.271518469 0.0212521814 0.253667384 -0.107426435 0.138436273 0.148320168
0.113634616 0.0766993389 0.104232013 0.161805689 -0.0247387532 0.177377447 0.014887807
-0.027520977 0.0395292751 0.0917593166 -0.0209308472 0.0389358699 0.108867563 -0.040171586
0.109164983 0.109077528 0.0840284079 -0.0462120622 0.146768913 -0.0951106697 -0.044938188
0.090661265 -0.088454552 -0.0809716731 0.00598325999 -0.161219612 -0.0982841551 0.0538021401
0.0687246248 -0.123334035 -0.109520651 0.0999329612 0.0887368694 -0.000925068918 0.0937321782
0.0352393761 -0.20030424 -0.0741679892 0.00480821449 -0.12009237 0.0846605971 0.101970546
0.0724187344 0.0188255943 -0.139540046 -0.0209358707 0.134637296 -0.0238137767 0.0167487897
0.120440848 0.0371732228 0.0627682358 0.185769826 -0.0995638967 -0.0309103355 0.0576818436
0.089893654 -0.0842140988 0.0193790942 -0.0850743577 -0.182290718 0.0321938843 0.189406171
-0.38107425 0.52784735 0.403784156 0.507439613 -0.470976621 -0.051692877 -0.400929868
-0.470810801 -0.23779884 -0.398107886 0.310091078 0.350805551 0.355659604 -0.340327173
-0.37158072 0.449865282 0.487134427 0.351752073 0.407999992 0.458336562 0.542367458
0.340794981 -0.273918331 0.494160265 0.382012457 0.478084147 0.154251114 0.563243389
0.0930864438 0.256528825 0.0276359618 0.37921384 -0.26071161 0.435198367 0.514844716
0.299464375 -0.365029901 0.518283188 -0.242972001 -0.310198814 -0.349727422 -0.412082136
0.420561939 0.319348425 0.508101165 -0.384741813 -0.327105582 0.500819445 0.513594568
0.378935426 0.491075665 0.0439411253 0.491744608 0.449744284 -0.237922713 0.467156261
0.43341288 0.448828787 0.481041908 0.32682097 0.109627075 0.492216945 -0.0913732052
0.478215665 -0.109014034 0.0494404323 0.0831655487 0.18084234 -0.0878097489 -0.0647569448
-0.0938514769 0.0800302997 -0.0316523798 -0.0274703316 0.00932121649 0.0597682483 0.122595072
-0.0550963245 -0.0973248184 -0.000531486585 0.185429603 -0.21887973 0.232141331 -0.035735853
-0.151467279 0.157137528 -0.123987086 0.095623292 0.180883199 -0.0598264486 -0.165328711
-0.0376230292 -0.0345115028 -0.400174737 -0.00225626864 0.198373899 0.198266372 -0.0381079167
-0.0250058826 -0.0950286239 0.255839854 -0.0865236744 0.170410559 0.0578959286 0.189839423
0.150067568 0.00128603366 0.00174437556 0.0610320866 0.0647092313 0.240686566 -0.065382421
0.064619258 0.090849705 -0.100423276 -0.0409602933 -0.0588127263 -0.0937863886 0.212627932
-0.021534713 -0.0287572164 0.0596632361 0.0883214176 0.000472711079 -0.137824014 0.0375005528
-0.0389045775 0.0613539666
""",
    ),
    _tensor(
        (32,),
        """
0.0421084352 -0.0603565909 -0.0257897936 -0.0674011037 0.0591762811 0.0527607016 0.154317811
0.120180599 0.116909415 0.180702463 0.0674975142 0.115732729 0.0639402121 0.189774752
0.152566522 0.0549716949 0.146988392 -0.0726673603 0.122394145 0.0379733592 0.10780745
0.0534064621 0.176412195 0.109331466 -0.103092156 -0.0857768282 0.0658973902 0.0845453441
-0.100487888 0.0784898177 -0.0480916202 0.0389111005
""",
    ),
    _tensor(
        (32, 1),
        """
-0.142034963 0.149310246 0.154490396 0.14216207 -0.187598616 0.447276771 -0.166442007
-0.170743123 -0.163758337 -0.208328709 0.135272816 0.138108119 0.135503754 -0.174437836
-0.178501889 0.191514924 0.20690006 0.206206858 0.162994921 0.252522051 0.178594619
0.143578932 -0.167377144 0.151492268 0.157668114 0.16762951 0.37496531 0.144773692
-0.000290764234 0.679784179 0 0.166046917
""",
    ),
    _tensor(
        (1,),
        """
-0.0413632058
""",
    ),
)
