# Educational use of UC Berkeley CS188 Pacman, http://ai.berkeley.edu.
# Retain the framework's attribution and follow the teaching staff's rules
# for distributing course solutions. This file is a complete team module.
"""Learn opponent tendencies, track hidden positions, and coordinate by EV."""

from collections import defaultdict, deque, namedtuple
import heapq
import math
import random
import time

from contest.capture_agents import CaptureAgent
from contest.distance_calculator import Distancer
from contest.game import Configuration, Directions
from contest.util import manhattan_distance


PLAN_SECONDS = 0.055
ROLLOUT_CYCLES = 12
ROLLOUT_SAMPLES = 4
MAX_PAIRS = 6
REPLAN_PLIES = 8
SWITCH_COST = 0.08
PRIOR_STRENGTH = 12
DISCOUNT = 0.97
EMERGENCY_LOAD = 8

# BEGIN TRAINED COUNTS -- replaced reproducibly by train_model.py
TRAINED_COUNTS = {'bank/2/1': [269, 24],
 'bank/3/1': [1876, 1491],
 'bank/3/2': [155, 4],
 'bank/4/1': [1037, 1182],
 'bank/4/2': [260, 144],
 'bank/4/3': [10, 0],
 'bank/5/1': [407, 347],
 'bank/5/2': [81, 79],
 'bank/5/3': [9, 7],
 'chase/2/1': [9, 0],
 'chase/3/1': [1541, 80],
 'chase/3/2': [32, 2],
 'chase/4/1': [1197, 104],
 'chase/4/2': [184, 11],
 'chase/4/3': [1, 0],
 'chase/5/1': [271, 33],
 'chase/5/2': [90, 4],
 'chase/5/3': [2, 0],
 'escape/2/1': [6, 4],
 'escape/3/1': [218, 271],
 'escape/4/1': [33, 40],
 'escape/4/2': [174, 145],
 'escape/5/2': [23, 18],
 'escape/5/3': [40, 51],
 'forage/2/1': [161, 0],
 'forage/3/1': [1910, 128],
 'forage/3/2': [36, 0],
 'forage/4/1': [1647, 157],
 'forage/4/2': [257, 38],
 'forage/4/3': [9, 0],
 'forage/5/1': [461, 40],
 'forage/5/2': [134, 27],
 'forage/5/3': [8, 0],
 'patrol/2/1': [645, 205],
 'patrol/3/1': [16052, 5146],
 'patrol/3/2': [902, 39],
 'patrol/4/1': [3522, 2646],
 'patrol/4/2': [1613, 808],
 'patrol/4/3': [1023, 221],
 'patrol/5/1': [675, 818],
 'patrol/5/2': [301, 222],
 'patrol/5/3': [487, 211]}
# END TRAINED COUNTS

STEPS = ((Directions.NORTH, (0, 1)), (Directions.SOUTH, (0, -1)),
         (Directions.EAST, (1, 0)), (Directions.WEST, (-1, 0)),
         (Directions.STOP, (0, 0)))
Task = namedtuple("Task", "kind target enemy", defaults=(None,))


def normalize(weights):
    total = sum(weights.values())
    return {p: value / total for p, value in weights.items() if value > 0} if total else {}


class Arena:
    """Known map geometry, shared by inference, navigation and local rollouts."""

    def __init__(self, state, distancer=None):
        walls = state.get_walls()
        self.midline, self.height = walls.width // 2, walls.height
        cells = set(walls.as_list(False))
        self.graph = {p: [(a, (p[0] + dx, p[1] + dy)) for a, (dx, dy) in STEPS
                          if (p[0] + dx, p[1] + dy) in cells] for p in cells}
        self.distancer = distancer or Distancer(state.data.layout)
        self.distancer.get_maze_distances()
        self.borders = {}
        for red in (False, True):
            x = self.midline - 1 if red else self.midline
            other = x + (1 if red else -1)
            self.borders[red] = [(x, y) for y in range(walls.height)
                                 if (x, y) in cells and (other, y) in cells]

    def home(self, pos, red):
        return (pos[0] < self.midline) == red

    def d(self, a, b):
        return self.distancer.get_distance(a, b)

    def border(self, state, index):
        return self.borders[state.is_on_red_team(index)] or [state.get_initial_agent_position(index)]

    def food(self, state, red):
        return (state.get_blue_food() if red else state.get_red_food()).as_list()

    def seen(self, state, index):
        red = state.is_on_red_team(index)
        ours = state.get_red_team_indices() if red else state.get_blue_team_indices()
        enemies = state.get_blue_team_indices() if red else state.get_red_team_indices()
        positions = [state.get_agent_position(i) for i in ours]
        return {i: state.get_agent_position(i) for i in enemies
                if state.get_agent_position(i) is not None
                and any(p is not None and manhattan_distance(p, state.get_agent_position(i)) <= 5
                        for p in positions)}

    def preferred(self, state, index, pos):
        """Partition legal moves into goal-directed moves and alternatives."""
        red = state.is_on_red_team(index)
        own = state.get_agent_state(index)
        others = state.get_blue_team_indices() if red else state.get_red_team_indices()
        invaders = [state.get_agent_position(i) for i in others
                    if state.get_agent_position(i) is not None
                    and not self.home(state.get_agent_position(i), not red)
                    and manhattan_distance(pos, state.get_agent_position(i)) <= 5]
        escape = False
        if self.home(pos, red) and invaders:
            context = "escape" if own.scared_timer else "chase"
            goals, escape = invaders, bool(own.scared_timer)
        elif not self.home(pos, red):
            guards = [state.get_agent_position(i) for i in others
                      if state.get_agent_position(i) is not None
                      and self.home(state.get_agent_position(i), not red)
                      and state.get_agent_state(i).scared_timer <= 3
                      and manhattan_distance(pos, state.get_agent_position(i)) <= 4]
            context = "bank" if own.num_carrying >= 4 or guards else "forage"
            goals = self.border(state, index) if context == "bank" else self.food(state, red)
        else:
            context, goals = "patrol", self.border(state, index)
        goals = goals or [pos]
        distances = {a: min(self.d(p, target) for target in goals) for a, p in self.graph[pos]}
        value = max(distances.values()) if escape else min(distances.values())
        preferred = {a for a, distance in distances.items() if distance == value}
        key = "%s/%s/%s" % (context, len(distances), len(preferred))
        return key, list(distances), preferred

    def route(self, start, target, red, risk=None, stay_home=False, recent=()):
        if start == target:
            return Directions.STOP
        if target not in self.graph:
            return None
        queue = [(manhattan_distance(start, target), 0, start, None)]
        best = {start: 0}
        while queue:
            _, cost, pos, first = heapq.heappop(queue)
            if cost != best[pos]:
                continue
            if pos == target:
                return first
            for action, nxt in self.graph[pos]:
                if nxt == pos or stay_home and not self.home(nxt, red):
                    continue
                step = 1 + (risk(nxt) if risk else 0)
                if pos == start:
                    step += 0.2 * recent.count(nxt)
                new = cost + step
                if new < best.get(nxt, float("inf")):
                    best[nxt] = new
                    heapq.heappush(queue, (new + manhattan_distance(nxt, target), new,
                                          nxt, first or action))
        return None


class OpponentModel:
    """Small Beta-smoothed frequency tables, not a neural network."""

    def __init__(self, uniform=False):
        self.uniform = uniform
        self.online = {}
        self.updates = 0

    def counts(self, index, key):
        cache_key = index, key
        if cache_key not in self.online:
            _, n, k = key.split("/")
            chance = int(k) / int(n)
            yes, no = TRAINED_COUNTS.get(key, (0, 0))
            mean = (yes + 2 * chance) / (yes + no + 2)
            strength = min(PRIOR_STRENGTH, yes + no)
            self.online[cache_key] = [mean * strength + 2 * chance,
                                      (1 - mean) * strength + 2 * (1 - chance)]
        return self.online[cache_key]

    def probabilities(self, arena, state, index, pos):
        key, actions, preferred = arena.preferred(state, index, pos)
        n, k = len(actions), len(preferred)
        if self.uniform or k == n:
            return {a: 1 / n for a in actions}
        yes, no = self.counts(index, key)
        p = yes / (yes + no)
        return {a: p / k if a in preferred else (1 - p) / (n - k) for a in actions}

    def learn(self, arena, state, index, pos, action):
        key, actions, preferred = arena.preferred(state, index, pos)
        if not self.uniform and len(preferred) < len(actions) and action in actions:
            self.counts(index, key)[0 if action in preferred else 1] += 1
            self.updates += 1


class BeliefTracker:
    def __init__(self, arena, state, indices, model, tracking=True):
        self.arena, self.indices, self.model = arena, indices, model
        self.enemies = [i for i in range(state.get_num_agents()) if i not in indices]
        self.beliefs = {i: {state.get_initial_agent_position(i): 1.0} for i in self.enemies}
        self.last_time = state.data.timeleft
        self.previous = state.deep_copy()
        self.processed = deque(maxlen=16)
        self.tracking = tracking
        self.recoveries = 0
        self.food_clues = 0

    def predict(self, state, enemy, belief):
        next_belief = defaultdict(float)
        for pos, mass in belief.items():
            for action, probability in self.model.probabilities(self.arena, state, enemy, pos).items():
                nxt = dict(self.arena.graph[pos])[action]
                next_belief[nxt] += mass * probability
        return dict(next_belief)

    def observe(self, state, observer):
        key = state.data.timeleft, observer
        if key in self.processed:
            return
        elapsed = max(0, self.last_time - state.data.timeleft)
        actors = [(observer - elapsed + j) % state.get_num_agents() for j in range(elapsed)]
        positions = {i: state.get_agent_position(i) for i in self.indices}
        defending = self.arena.food(state, not state.is_on_red_team(observer))
        old_food = set(self.arena.food(self.previous, not state.is_on_red_team(observer)))
        missing = old_food - set(defending)
        readings = state.get_agent_distances()
        for enemy in self.enemies:
            steps = actors.count(enemy)
            before = self.previous.get_agent_position(enemy)
            now = state.get_agent_position(enemy)
            if before is not None and now is not None and steps == 1:
                delta = now[0] - before[0], now[1] - before[1]
                action = next((a for a, vector in STEPS if vector == delta), None)
                previous_agent = self.previous.get_agent_state(enemy)
                current_agent = state.get_agent_state(enemy)
                captured = (previous_agent.num_carrying > current_agent.num_carrying
                            and previous_agent.num_returned == current_agent.num_returned)
                if action is not None and not captured:
                    self.model.learn(self.arena, self.previous, enemy, before, action)
            belief = self.beliefs[enemy]
            if self.tracking:
                for _ in range(steps):
                    belief = self.predict(self.previous, enemy, belief)
            else:
                belief = {p: 1.0 for p in self.arena.graph}
            if now is not None:
                self.beliefs[enemy] = {now: 1.0}
                continue
            enemy_state = state.get_agent_state(enemy)
            enemy_red = state.is_on_red_team(enemy)
            allowed = [p for p in self.arena.graph
                       if (not self.arena.home(p, enemy_red)) == enemy_state.is_pacman
                       and all(manhattan_distance(p, teammate) > 5 for teammate in positions.values())
                       and not (enemy_state.is_pacman and p in defending)]
            prior = self.previous.get_agent_state(enemy)
            if (prior.is_pacman and not enemy_state.is_pacman
                    and prior.num_carrying > enemy_state.num_carrying
                    and prior.num_returned == enemy_state.num_returned):
                spawn = state.get_initial_agent_position(enemy)
                respawn = {spawn: 1.0}
                for _ in range(steps):
                    respawn = self.predict(state, enemy, respawn)
                belief = {p: respawn.get(p, 0) + (1 if p == spawn else 0) for p in allowed}
            # With one enemy move between observations, one missing dot identifies its eater.
            clue = (next(iter(missing)) if self.tracking and len(missing) == 1 and steps == 1
                    and sum(actors.count(e) for e in self.enemies) == 1 and enemy_state.is_pacman else None)
            if clue is not None and clue in allowed:
                belief = {clue: 1.0}
                self.food_clues += 1
            weighted = {}
            for p in allowed:
                likelihood = 1.0
                if readings is not None:
                    distance = manhattan_distance(positions[observer], p)
                    likelihood = state.get_distance_prob(distance, readings[enemy])
                weighted[p] = belief.get(p, 0) * likelihood
            posterior = normalize(weighted)
            if not posterior:
                # Captures, ambiguous evidence or an approximate model can exhaust support.
                posterior = normalize({p: state.get_distance_prob(
                    manhattan_distance(positions[observer], p), readings[enemy])
                    if readings is not None else 1.0 for p in allowed})
                self.recoveries += 1
            self.beliefs[enemy] = posterior or {state.get_initial_agent_position(enemy): 1.0}
        self.previous = state.deep_copy()
        self.last_time = state.data.timeleft
        self.processed.append(key)


def effective_task(arena, state, index, task):
    pos = state.get_agent_position(index)
    red = state.is_on_red_team(index)
    own = state.get_agent_state(index)
    border = arena.border(state, index)
    home = min(border, key=lambda p: arena.d(pos, p))
    food = arena.food(state, red)
    remaining = state.data.timeleft // state.get_num_agents()
    if own.num_carrying and (own.num_carrying >= EMERGENCY_LOAD
                            or remaining <= arena.d(pos, home) + 4):
        return Task("bank", home)
    if task.kind in ("intercept", "guard") and not arena.home(pos, red):
        return Task("bank", home)
    if task.kind == "intercept":
        visible = arena.seen(state, index).get(task.enemy)
        if visible is not None and state.get_agent_state(task.enemy).is_pacman:
            if own.scared_timer:
                return Task("guard", max(border, key=lambda p: arena.d(p, visible)))
            return Task("intercept", visible, task.enemy)
        if not state.get_agent_state(task.enemy).is_pacman:
            return Task("guard", home)
    completed = ((task.kind == "bank" and arena.home(pos, red) and not own.num_carrying)
                 or (task.kind == "raid" and task.target not in food)
                 or (task.kind == "capsule" and task.target not in state.get_capsules()))
    if completed:
        if own.num_carrying and (task.kind == "capsule" or not food):
            return Task("bank", home)
        return Task("raid", min(food, key=lambda p: arena.d(pos, p))) if food else Task("guard", home)
    return task


def visible_risk(arena, state, index, pos):
    red, own = state.is_on_red_team(index), state.get_agent_state(index)
    penalty = 0
    for enemy, location in arena.seen(state, index).items():
        other = state.get_agent_state(enemy)
        dangerous = ((not arena.home(pos, red) and not other.is_pacman and other.scared_timer <= 3)
                     or (arena.home(pos, red) and own.scared_timer > 0 and other.is_pacman))
        if dangerous:
            distance = arena.d(pos, location)
            penalty += {0: 2000, 1: 1000, 2: 35, 3: 8, 4: 2}.get(distance, 0)
    return penalty


def rollout_move(arena, state, index, task):
    task = effective_task(arena, state, index, task)
    pos, red = state.get_agent_position(index), state.is_on_red_team(index)
    stay_home = task.kind in ("guard", "intercept") and arena.home(pos, red)
    candidates = [(a, p) for a, p in arena.graph[pos] if not stay_home or arena.home(p, red)]
    return max(candidates, key=lambda item: (
        -arena.d(item[1], task.target) - visible_risk(arena, state, index, item[1]),
        item[0] != Directions.STOP))[0]


def navigation_move(arena, state, index, task, risk_map, recent=()):
    """Use the same first-step navigation in planning and real execution."""
    task = effective_task(arena, state, index, task)
    pos, red = state.get_agent_position(index), state.is_on_red_team(index)
    own = state.get_agent_state(index)
    risk = lambda p: risk_map.get(p, 0) * (1 + own.num_carrying / 4)
    stay_home = task.kind in ("guard", "intercept") and arena.home(pos, red)
    planned = arena.route(pos, task.target, red, risk, stay_home, recent)
    legal, options = state.get_legal_actions(index), []
    expected_positions = dict(arena.graph[pos])
    for action in legal:
        successor = state.generate_successor(index, action)
        nxt = successor.get_agent_position(index)
        if stay_home and not arena.home(nxt, red):
            continue
        safety = -10000 * (nxt != expected_positions[action]) - visible_risk(arena, successor, index, nxt)
        options.append((action, nxt, safety))
    intended = next((item for item in options if item[0] == planned), None)
    if intended is not None and intended[2] > -1000:
        return intended[0]
    return max(options, key=lambda item: (item[2], -recent.count(item[1]),
                                          item[0] != Directions.STOP))[0] if options else legal[0]


def terminal_value(arena, state, red):
    """Heuristic tail value; carried food is NOT treated as banked score."""
    score = state.get_score() * (1 if red else -1)
    if state.is_over() or state.data.timeleft <= 0:
        return score + (30 if score > 0 else -30 if score < 0 else 0)
    potential = 0
    moves = state.data.timeleft // state.get_num_agents()
    for index in range(state.get_num_agents()):
        own_red = state.is_on_red_team(index)
        pos = state.get_agent_position(index)
        distance = min(arena.d(pos, p) for p in arena.border(state, index))
        own = state.get_agent_state(index)
        sign = 1 if own_red == red else -1
        if own.num_carrying and distance < moves:
            danger = visible_risk(arena, state, index, pos)
            safety = 0.15 if danger >= 1000 else 0.6 if danger >= 35 else 1.0
            potential += sign * 0.65 * own.num_carrying * DISCOUNT ** distance * safety
        elif not own.num_carrying:
            food = arena.food(state, own_red)
            if food:
                closest = min(food, key=lambda p: arena.d(pos, p))
                trip = arena.d(pos, closest) + min(arena.d(closest, p) for p in arena.border(state, index))
                if trip < moves:
                    potential += sign * DISCOUNT ** trip
    return score + potential


class BudgetExpired(Exception):
    pass


class TeamCoordinator:
    def __init__(self, indices, variant="full"):
        self.indices, self.variant = tuple(indices), variant
        self.arena = None

    def reset(self, state, distancer):
        self.arena = Arena(state, distancer)
        self.model = OpponentModel(uniform=self.variant == "uniform")
        self.tracker = BeliefTracker(self.arena, state, self.indices, self.model,
                                     tracking=self.variant != "no_tracking")
        self.rng = random.Random(7301 + self.indices[0])
        self.assignments = {}
        self.plan_time = None
        self.signature = None
        self.last_evaluation = []
        self.history = deque(maxlen=120)
        self.stats = defaultdict(int)
        self.recent = {i: deque(maxlen=8) for i in self.indices}
        self.planning_risks = {i: {} for i in self.indices}

    def risk_map(self, state, index):
        arena = self.arena
        red, own = state.is_on_red_team(index), state.get_agent_state(index)
        result = defaultdict(float)
        for enemy, belief in self.tracker.beliefs.items():
            other = state.get_agent_state(enemy)
            if (not other.is_pacman and other.scared_timer > 3) or (other.is_pacman and not own.scared_timer):
                continue
            for location, mass in belief.items():
                queue, seen = deque([(location, 0)]), {location}
                while queue:
                    cell, distance = queue.popleft()
                    if (not arena.home(cell, red)) != other.is_pacman:
                        result[cell] += mass * (2000, 1000, 35, 8)[distance]
                    if distance < 3:
                        for _, nxt in arena.graph[cell]:
                            if nxt not in seen:
                                seen.add(nxt)
                                queue.append((nxt, distance + 1))
        return result

    def tasks(self, state, index):
        arena, tracker = self.arena, self.tracker
        pos, red = state.get_agent_position(index), state.is_on_red_team(index)
        own = state.get_agent_state(index)
        border = arena.border(state, index)
        result = []
        if own.num_carrying:
            result.append(Task("bank", min(border, key=lambda p: arena.d(pos, p))))
        food = arena.food(state, red)
        for upper in (False, True):
            group = [p for p in food if (p[1] >= arena.height // 2) == upper]
            if group:
                result.append(Task("raid", min(group, key=lambda p: arena.d(pos, p))))
        if len([t for t in result if t.kind == "raid"]) < 2:
            result.extend(Task("raid", p) for p in sorted(food, key=lambda p: arena.d(pos, p))[:2])
        for enemy, belief in tracker.beliefs.items():
            if state.get_agent_state(enemy).is_pacman and belief:
                target = max(belief, key=lambda p: belief[p] / (1 + arena.d(pos, p)))
                result.append(Task("intercept", target, enemy))
        result.append(Task("guard", min(border, key=lambda p: arena.d(pos, p))))
        capsules = state.get_blue_capsules() if red else state.get_red_capsules()
        if capsules:
            closest = min(capsules, key=lambda p: arena.d(pos, p))
            if arena.d(pos, closest) <= 6:
                result.append(Task("capsule", closest))
        old = self.assignments.get(index)
        if old and old.kind == "raid" and old.target in food:
            result.append(old)
        remaining = state.data.timeleft // state.get_num_agents()
        if own.num_carrying and remaining <= min(arena.d(pos, p) for p in border) + 4:
            result = [task for task in result if task.kind == "bank"]
        if self.variant == "fixed":
            attack = index == self.indices[0]
            result = [t for t in result if (t.kind not in ("guard", "intercept")) == attack]
        return list(dict.fromkeys(result)) or [Task("guard", border[0])]

    def estimate(self, state, index, task):
        arena = self.arena
        distance = arena.d(state.get_agent_position(index), task.target)
        if task.kind == "bank":
            return state.get_agent_state(index).num_carrying * DISCOUNT ** distance
        if task.kind == "raid":
            back = min(arena.d(task.target, p) for p in arena.border(state, index))
            return 3 * DISCOUNT ** (distance + back)
        if task.kind == "intercept":
            return (state.get_agent_state(task.enemy).num_carrying + 1) / (1 + distance / 5)
        return (0.4 if task.kind == "capsule" else 0.2) * DISCOUNT ** distance

    @staticmethod
    def same_job(a, b):
        return (a is not None and b is not None and a.kind == b.kind
                and (a.enemy == b.enemy if a.kind == "intercept" else
                     a.target == b.target if a.kind == "raid" else True))

    def pairs(self, state):
        a, b = self.indices
        ranked = []
        for first in self.tasks(state, a):
            for second in self.tasks(state, b):
                both_defend = first.kind in ("guard", "intercept") and second.kind in ("guard", "intercept")
                invaders = [state.get_agent_state(e) for e in self.tracker.enemies
                            if state.get_agent_state(e).is_pacman]
                protect_lead = self.arena is not None and state.data.timeleft < 100 and (
                    state.get_score() * (1 if state.is_on_red_team(a) else -1)) > 0
                if both_defend and len(invaders) < 2 and not any(e.num_carrying >= 6 for e in invaders) and not protect_lead:
                    continue
                if first.kind == second.kind == "raid" and first.target == second.target:
                    continue
                if first.kind == second.kind == "intercept" and first.enemy == second.enemy:
                    continue
                value = self.estimate(state, a, first) + self.estimate(state, b, second)
                ranked.append((value, (first, second)))
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected, categories = [], set()
        for _, pair in ranked:
            category = tuple(t.kind in ("guard", "intercept") for t in pair)
            if category not in categories:
                selected.append(pair)
                categories.add(category)
        old = tuple(self.assignments.get(i) for i in self.indices)
        if None not in old and any(pair == old for _, pair in ranked) and old not in selected:
            selected.append(old)
        for _, pair in ranked:
            if len(selected) >= MAX_PAIRS:
                break
            if pair not in selected:
                selected.append(pair)
        return selected or [(self.tasks(state, a)[0], self.tasks(state, b)[0])]

    def sample_world(self, state):
        world = state.deep_copy()
        for enemy, belief in self.tracker.beliefs.items():
            if world.get_agent_position(enemy) is None:
                positions, weights = zip(*belief.items())
                pos = self.rng.choices(positions, weights=weights)[0]
                other = world.get_agent_state(enemy)
                other.configuration = Configuration(pos, Directions.STOP)
                other.is_pacman = not self.arena.home(pos, world.is_on_red_team(enemy))
        return world

    def rollout(self, world, pair, actor, seed, deadline):
        rng = random.Random(seed)
        jobs = dict(zip(self.indices, pair))
        for step in range(ROLLOUT_CYCLES * world.get_num_agents()):
            if step % 4 == 0 and time.perf_counter() >= deadline:
                raise BudgetExpired
            if world.is_over() or world.data.timeleft <= 0:
                break
            if actor in jobs:
                if step < world.get_num_agents() and hasattr(self, "planning_risks"):
                    action = navigation_move(self.arena, world, actor, jobs[actor],
                                             self.planning_risks[actor], self.recent[actor])
                else:
                    action = rollout_move(self.arena, world, actor, jobs[actor])
            else:
                distribution = self.model.probabilities(self.arena, world, actor,
                                                         world.get_agent_position(actor))
                actions, weights = zip(*distribution.items())
                action = rng.choices(actions, weights=weights)[0]
            world = world.generate_successor(actor, action)
            actor = (actor + 1) % world.get_num_agents()
        return terminal_value(self.arena, world, world.is_on_red_team(self.indices[0]))

    def replan(self, state, observer):
        candidates = self.pairs(state)
        self.planning_risks = {i: self.risk_map(state, i) for i in self.indices}
        deadline = time.perf_counter() + PLAN_SECONDS
        sums = [0.0] * len(candidates)
        completed = 0
        for _ in range(ROLLOUT_SAMPLES):
            scenario, seed = self.sample_world(state), self.rng.randrange(2 ** 31)
            round_values = []
            try:
                for pair in candidates:
                    round_values.append(self.rollout(scenario.deep_copy(), pair, observer, seed, deadline))
            except BudgetExpired:
                break
            # Only complete rounds count: every candidate gets identical scenario samples.
            sums = [a + b for a, b in zip(sums, round_values)]
            completed += 1
        switching = [sum(SWITCH_COST for index, task in zip(self.indices, pair)
                         if index in self.assignments and not self.same_job(task, self.assignments[index]))
                     for pair in candidates]
        if completed:
            values = [total / completed - cost for total, cost in zip(sums, switching)]
        else:
            self.stats["budget_fallbacks"] += 1
            values = [sum(self.estimate(state, i, task) for i, task in zip(self.indices, pair)) - cost
                      for pair, cost in zip(candidates, switching)]
        best = max(range(len(candidates)), key=lambda i: values[i])
        chosen = candidates[best]
        for index, task in zip(self.indices, chosen):
            if index in self.assignments and not self.same_job(task, self.assignments[index]):
                self.stats["task_switches"] += 1
        self.assignments = dict(zip(self.indices, chosen))
        kinds = tuple(task.kind for task in chosen)
        self.history.append((state.data.timeleft, kinds))
        self.stats["both_defend" if all(k in ("guard", "intercept") for k in kinds) else
                   "both_attack" if all(k not in ("guard", "intercept") for k in kinds) else "split"] += 1
        self.stats["replans"] += 1
        self.stats["rollouts"] += completed * len(candidates)
        self.last_evaluation = [(pair, value, completed) for pair, value in zip(candidates, values)]
        self.plan_time = state.data.timeleft

    def job(self, state, observer):
        self.tracker.observe(state, observer)
        signature = (state.get_score(), tuple(state.get_agent_state(i).is_pacman
                                              for i in self.tracker.enemies), len(state.get_capsules()))
        completed_bank = any(task.kind == "bank" and not state.get_agent_state(i).num_carrying
                             and self.arena.home(state.get_agent_position(i), state.is_on_red_team(i))
                             for i, task in self.assignments.items())
        if (self.plan_time is None or self.plan_time - state.data.timeleft >= REPLAN_PLIES
                or signature != self.signature or completed_bank):
            self.replan(state, observer)
        self.signature = signature
        return self.assignments[observer]


class BayesianAgent(CaptureAgent):
    def __init__(self, index, coordinator):
        super().__init__(index)
        self.coordinator = coordinator

    def register_initial_state(self, state):
        super().register_initial_state(state)
        if self.index == self.coordinator.indices[0] or self.coordinator.arena is None:
            self.coordinator.reset(state, self.distancer)

    def choose_action(self, state):
        memory = self.coordinator
        task = effective_task(memory.arena, state, self.index, memory.job(state, self.index))
        arena = memory.arena
        pos = state.get_agent_position(self.index)
        chosen = navigation_move(arena, state, self.index, task, memory.risk_map(state, self.index),
                                 memory.recent[self.index])
        memory.recent[self.index].append(pos)
        memory.stats["actions"] += 1
        return chosen


def create_team(first_index, second_index, is_red, first="BayesianAgent", second="BayesianAgent",
                num_training=0, variant="full"):
    if variant not in ("full", "uniform", "fixed", "no_tracking"):
        raise ValueError("Unknown team variant: " + str(variant))
    coordinator = TeamCoordinator((first_index, second_index), variant)
    return [BayesianAgent(first_index, coordinator), BayesianAgent(second_index, coordinator)]
