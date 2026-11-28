import collections
import functools
import typing

import pacai.agents.mdp
import pacai.capture.gamestate
import pacai.core.action
import pacai.core.agent
import pacai.core.agentaction
import pacai.core.agentinfo
import pacai.core.board
import pacai.core.gamestate
import pacai.core.features
import pacai.core.mdp
import pacai.pacman.board


# Opponent position guesses.
DISTANCE_FALLBACK = 1000.0  # Distance used when there's no path.
MAX_BELIEF_POSITIONS = 250  # Cap on tiles we track per hidden opponent.
INITIAL_HIDDEN_CONFIDENCE = 0.75  # They probably start at their spawn, but we haven't seen them.
BELIEF_CONFIDENCE_DECAY = 0.97  # Trust a hidden opponent's guess a bit less each turn.
FOOD_LOSS_EVIDENCE_WEIGHT = 3.0  # Food that went missing is a strong hint.
FOOD_NEIGHBOR_EVIDENCE_WEIGHT = 1.0  # Tiles next to it are a weaker hint.
OLD_BELIEF_WEIGHT = 0.35  # How much of the old guess to keep when food goes missing.
NEW_EVIDENCE_WEIGHT = 0.65  # How much weight the missing food gets.
FOOD_EVIDENCE_CONFIDENCE_FLOOR = 0.8  # Missing food means we're fairly sure someone is there.
MIN_INVADER_CONFIDENCE = 0.12  # Below this, ignore the guess.
HIDDEN_GHOST_RISK_RADIUS = 2  # Only hidden ghosts this close count as risk.
HIDDEN_GHOST_RISK_SCALE = 3.0  # Turns the risk into a 0-1 value.

# Action scoring weights.
REVERSE_ACTION_PENALTY = 1.0  # Small cost for turning around without making progress.
DEFENSE_ENTER_URGENCY = 0.78  # Switch to defense above this urgency.
DEFENSE_EXIT_URGENCY = 0.62  # Go back to offense below this urgency.
DEFENSE_DISTANCE_WEIGHT = 3.0  # Cost per step away from an invader.
FOOD_GHOST_ALERT_DISTANCE = 4  # Ghosts this close to food make it riskier.
FOOD_GHOST_DISTANCE_PENALTY = 2.0  # Extra cost per step the ghost is closer.
FOOD_GHOST_RISK_WEIGHT = 4.0  # How much hidden-ghost risk counts when picking food.
FOOD_TARGET_SWITCH_MARGIN = 3.0  # Only switch food targets if the new one is this much better.
TEAM_FOOD_REGION_PENALTY = 16.0  # Cost for food outside this agent's half of the board.
GHOST_DISTANCE_FALLBACK = DISTANCE_FALLBACK  # Used when no dangerous ghost is visible.
CAPSULE_GHOST_ALERT_DISTANCE = 8  # Start thinking about capsules when a ghost is this close.
CAPSULE_GUARD_RADIUS = 5.0  # A ghost this close to a capsule is guarding it.
CAPSULE_GUARD_PENALTY_WEIGHT = 1.5  # Cost for a guarded capsule.
CAPSULE_EXTRA_TRAVEL_ALLOWANCE = 5.0  # Detour we'll take to get a capsule.
TARGET_DISTANCE_WEIGHT = 2.0  # Cost per step away from the target.
FOOD_REWARD = 16.0  # Bonus for a move that eats food.
CAPSULE_REWARD = 20.0  # Bonus for a move that eats a capsule.
GHOST_DANGER_PENALTIES = {1: 100.0, 2: 35.0, 3: 12.0, 4: 4.0}  # Cost by distance to a ghost.
HIDDEN_GHOST_SCORE_PENALTY = 100.0  # Cost for moving near a likely hidden ghost.
TRAP_ALERT_DISTANCE = 3.0  # Start escaping when a threat is this close.
TRAP_ESCAPE_WEIGHT = 20.0  # Weight for getting farther from the threat.
TRAP_ROUTE_COST = 0.35  # Cost per step to reach a safe spot.
TRAP_BAIT_WEIGHT = 12.0  # When cornered, weight for letting the threat chase us.
TRAP_ALLY_SEPARATION_WEIGHT = 2.0  # When cornered, weight for staying away from our teammate.
DEAD_END_ALERT_DISTANCE = 7.0  # Check the escape race when a threat is this close.
DEAD_END_ESCAPE_BONUS = 1000.0  # Big bonus so escaping beats everything else.
DEAD_END_DELAY_BONUS = 300.0  # Bonus for stalling when we'll lose the race.
DEAD_END_EXIT_PROGRESS_BONUS = 1000.0  # Bonus for heading toward the exit.
INTERCEPT_LATE_PENALTY = 3.0  # Cost for getting to the intercept tile after the invader.
INTERCEPT_MARGIN_REWARD = 0.25  # Small bonus for getting there first.
SCARED_SAFE_DISTANCE = 2.0  # Distance to keep from invaders while scared.
SCARED_DISTANCE_WEIGHT = 18.0  # Weight for staying at that distance.
SCARED_DEATH_PENALTY = 500.0  # Cost for running into an invader while scared.
SCARED_FOOD_BONUS = 35.0  # Bonus for eating food while scared.
SCARED_Q_VALUE_WEIGHT = 1.0  # How much learned Q-values count while scared.
SCARED_AMBUSH_WEIGHT = 6.0  # Weight for staying near the invader's route while scared.
SCARED_ATTACK_TIMER_MIN = 6  # Scared turns left needed to go attack instead.
SCARED_ATTACK_SCORE_THRESHOLD = -20.0  # Attack if we're behind by this much.
SCARED_ATTACK_FOOD_THRESHOLD = 3  # Or if we only need this many more pellets.
SCARED_SACRIFICE_TIMER_MIN = 12  # Scared turns left needed before getting eaten on purpose.
SCARED_SACRIFICE_FOOD_DISTANCE = 4.0  # Only do it if the invader is at least this far from food.
ENDGAME_FOOD_THRESHOLD = 5  # Food left when we start checking food runs.
ENDGAME_FOOD_RUN_WEIGHT = 24.0  # Bonus per pellet we can safely grab in a row.
ENDGAME_TARGET_THRESHOLD = 3  # Food left when we just go for the closest pellet.
ENDGAME_TARGET_SWITCH_MARGIN = 5.0  # Only switch endgame targets if the new one is this much better.
ENDGAME_PROGRESS_BONUS = 45.0  # Bonus per step toward the endgame target.
FINAL_FOOD_BONUS = 5000.0  # The last pellet wins the game.
ENTRY_Q_VALUE_WEIGHT = 0.1  # How much the learned entry weights count.
ENTRY_EXPLORATION_WINDOW = 6.0  # Entries within this cost of the best can be explored.
ENTRY_MISMATCH_PENALTY = 100.0  # Cost for crossing somewhere other than the planned entry.


def create_team() -> list[pacai.core.agentinfo.AgentInfo]:
    """
    Two offensive agents, one for each half of the board (row_region). Either one switches to defense
    when an invader shows up. training = True so they keep updating weights during the game.
    exploration_rate = 0.0 so they never make random moves in real games.
    """

    return [
        pacai.core.agentinfo.AgentInfo(
            name = f"{__name__}.OffensiveCaptureAgent",
            role = "offense",
            row_region = 0,
            training = True,
            learning_rate = 0.2,
            discount_rate = 0.9,
            exploration_rate = 0.0),
        pacai.core.agentinfo.AgentInfo(
            name = f"{__name__}.OffensiveCaptureAgent",
            role = "offense",
            row_region = 1,
            training = True,
            learning_rate = 0.2,
            discount_rate = 0.9,
            exploration_rate = 0.0),
    ]


class _ApproximateQLearningAgent(pacai.agents.mdp.MDPAgent):
    """
    Approximate Q-learning (Q-value = weights * features).
    Copied from our learning.py, since only capture.py gets submitted.
    """

    def __init__(self,
            feature_extractor_func: pacai.core.features.FeatureExtractor = pacai.core.features.score_feature_extractor,
            training_info: dict[str, typing.Any] | None = None,
            **kwargs: typing.Any) -> None:
        # Weights need to exist before we load training info into them.
        self.weights: pacai.core.features.WeightDict = pacai.core.features.WeightDict()
        self.feature_extractor_func: pacai.core.features.FeatureExtractor = feature_extractor_func

        super().__init__(**kwargs)

        # Last state we saw. The reward is the score change since then.
        self.last_state: pacai.core.gamestate.GameState | None = None

        if (training_info is not None):
            self.unpack_training_info(training_info)

    def pack_training_info(self) -> dict[str, typing.Any]:
        """Training info for the next game (just the weights)."""

        return {
            'weights': self.weights,
        }

    def unpack_training_info(self, data: dict[str, typing.Any]) -> None:
        """Load weights saved by pack_training_info()."""

        # The game wraps saved data in a 'training_info' key.
        data = data.get('training_info', data)
        self.weights = pacai.core.features.WeightDict(data.get('weights', {}))

    def game_start(self, initial_state: pacai.core.gamestate.GameState) -> None:
        self.last_state = initial_state

    def game_complete_full(self,
            final_state: pacai.core.gamestate.GameState,
            ) -> pacai.core.agentaction.AgentAction:
        self.update(final_state)

        agent_action = super().game_complete_full(final_state)
        agent_action.training_info['training_info'] = self.pack_training_info()
        return agent_action

    def update(self, new_state: pacai.core.gamestate.GameState) -> None:
        """Learn from what changed since the last state we saw (reward = score change)."""

        last_action = new_state.get_last_agent_action(self.agent_index)
        if (last_action is None):
            # First time we see the board (another agent may have moved first).
            self.last_state = new_state.copy()
            return

        old_state = self.last_state
        self.last_state = new_state.copy()

        if ((old_state is None) or (not self.training)):
            return

        # The game can clear the active agent index before this runs, so use ours.
        old_position = old_state.get_agent_position(self.agent_index)
        if (old_position is None):
            # We weren't on the board last turn (got eaten).
            return

        new_position = new_state.get_agent_position(self.agent_index)
        score_delta = new_state.score - old_state.score
        self.update_qvalue(score_delta, last_action, old_state, new_state, old_position, new_position)

    def get_mdp_state_value(self, mdp_state: pacai.core.mdp.MDPStatePosition, game_state: pacai.core.gamestate.GameState) -> float:
        if (game_state.game_over or mdp_state.is_terminal()):
            return 0.0

        legal_actions = game_state.get_legal_actions(mdp_state.position)
        if (len(legal_actions) == 0):
            return 0.0

        return max(self.get_qvalue(mdp_state, game_state, action) for action in legal_actions)

    def get_policy_action(self, mdp_state: pacai.core.mdp.MDPStatePosition, game_state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        # MDPAgent requires this, but our agents pick moves in their own get_action().
        legal_actions = game_state.get_legal_actions(mdp_state.position)
        if (len(legal_actions) == 0):
            return pacai.core.action.STOP

        qvalues = [(self.get_qvalue(mdp_state, game_state, action), action) for action in legal_actions]
        best_value = max(qvalue for (qvalue, _) in qvalues)
        best_actions = [action for (qvalue, action) in qvalues if qvalue == best_value]
        return self.rng.choice(best_actions)

    def get_qvalue(self,
            mdp_state: pacai.core.mdp.MDPStatePosition,
            game_state: pacai.core.gamestate.GameState,
            action: pacai.core.action.Action,
            ) -> float:
        """weights * features for this action."""

        features = self.feature_extractor_func(game_state, action, agent = self)
        return sum(self.weights.get(feature, 0.0) * value for (feature, value) in features.items())

    def update_qvalue(self,
            reward: float,
            action: pacai.core.action.Action,
            old_game_state: pacai.core.gamestate.GameState, new_game_state: pacai.core.gamestate.GameState,
            old_position: pacai.core.board.Position | None, new_position: pacai.core.board.Position | None,
            ) -> None:
        """Approximate Q-learning weight update."""

        if (old_position is None):
            return

        old_features = self.feature_extractor_func(old_game_state, action, agent = self)
        old_qvalue = sum(self.weights.get(feature, 0.0) * value for (feature, value) in old_features.items())

        next_value = 0.0
        if ((new_position is not None) and (not new_game_state.game_over)):
            new_mdp_state = self.mdp_state_class(position = new_position, game_state = new_game_state)
            next_value = self.get_mdp_state_value(new_mdp_state, new_game_state)

        difference = reward + self.discount_rate * next_value - old_qvalue
        for (feature, value) in old_features.items():
            self.weights[feature] = self.weights.get(feature, 0.0) + self.learning_rate * difference * value


class _CaptureAgent(_ApproximateQLearningAgent):
    """Shared helpers for both agents: distances, board sides, opponent guesses, dead ends, and picking actions."""

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(feature_extractor_func = _capture_rl_features, **kwargs)
        if (not hasattr(self, "role")):
            self.role = "offense"
        self._distances: dict[
            pacai.core.board.Position,
            dict[pacai.core.board.Position, int]
        ] = {}
        self._current_board_width = 0
        self._current_board_height = 0
        self._beliefs: dict[int, dict[pacai.core.board.Position, float]] = {}
        self._belief_confidence: dict[int, float] = {}
        self._last_home_food: set[pacai.core.board.Position] = set()
        self._boundary_entries: dict[
            str,
            tuple[pacai.core.board.Position, pacai.core.board.Position]
        ] = {}
        self._entry_by_away_position: dict[pacai.core.board.Position, str] = {}
        self._active_entry_id: str | None = None
        self._planned_entry_id: str | None = None
        self._planned_entry_target: pacai.core.board.Position | None = None
        self._dead_end_depth: dict[pacai.core.board.Position, int] = {}
        self._defense_mode: bool | None = None

    def game_start(self, initial_state: pacai.core.gamestate.GameState) -> None:
        self._current_board_width = initial_state.board.width
        self._current_board_height = initial_state.board.height
        positions = [
            pacai.core.board.Position(row, col)
            for row in range(initial_state.board.height)
            for col in range(initial_state.board.width)
            if not initial_state.board.is_wall(pacai.core.board.Position(row, col))
        ]

        # BFS from every open tile once at the start, so distance lookups are fast during the game.
        for start in positions:
            distances = {start: 0}
            frontier = collections.deque([start])
            while (frontier):
                current = frontier.popleft()
                next_distance = distances[current] + 1
                for (_, neighbor) in initial_state.board.get_neighbors(current):
                    if (neighbor in distances):
                        continue
                    distances[neighbor] = next_distance
                    frontier.append(neighbor)
            self._distances[start] = distances

        self._dead_end_depth = self._compute_dead_end_depth(initial_state.board, positions)

        # Each pair of neighboring home/away tiles is a crossing. The id is "row_col".
        for home_position in positions:
            if (not self._is_home_side(home_position)):
                continue

            for (_, away_position) in initial_state.board.get_neighbors(home_position):
                if (self._is_home_side(away_position)):
                    continue

                boundary_col = min(home_position.col, away_position.col)
                entry_id = f"{home_position.row}_{boundary_col}"
                self._boundary_entries[entry_id] = (home_position, away_position)
                self._entry_by_away_position[away_position] = entry_id

        self._last_home_food = {
            food for food in initial_state.board.get_marker_positions(pacai.pacman.board.MARKER_PELLET)
            if self._is_home_side(food)
        }
        self._update_opponent_beliefs(
            typing.cast(pacai.capture.gamestate.GameState, initial_state),
            use_food_evidence = False)
        super().game_start(initial_state)

    def _distance(self,
            first: pacai.core.board.Position,
            second: pacai.core.board.Position) -> float:
        """Maze distance between two tiles (DISTANCE_FALLBACK if there's no path)."""
        return float(self._distances.get(first, {}).get(second, DISTANCE_FALLBACK))

    def _is_home_side(self, position: pacai.core.board.Position) -> bool:
        """True if the tile is on our side (left for red, right for blue)."""
        is_left_side = position.col < (self._current_board_width / 2)
        return is_left_side == (self.agent_index % 2 == 0)

    def _team_row_region(self, position: pacai.core.board.Position) -> int:
        """
        0 or 1 for which half (by row) the tile is in, from our side.
        Blue's board is rotated 180 degrees, so we flip the row for blue.
        That way each teammate covers the same area on both colors.
        """
        row = position.row
        if (self.agent_index % 2 == 1):
            row = self._current_board_height - 1 - row

        return int(row >= (self._current_board_height / 2))

    def _best_action(self, action_scores: dict[pacai.core.action.Action, float]) -> pacai.core.action.Action:
        """
        Highest-scoring action. On ties, moving beats STOP, then we go by _compass_order().
        Blue uses a mirrored order so red and blue make the same choices on the rotated board.
        """
        if (not action_scores):
            return pacai.core.action.STOP

        best_score = max(action_scores.values())
        best_actions = [action for (action, score) in action_scores.items() if (score == best_score)]

        moving_actions = [action for action in best_actions if (action != pacai.core.action.STOP)]
        if (moving_actions):
            best_actions = moving_actions

        if (len(best_actions) == 1):
            return best_actions[0]

        return min(best_actions, key = self._compass_order().index)

    def _compass_order(self) -> list[pacai.core.action.Action]:
        """Tie-break order for moves: N, E, S, W for red and the mirrored S, W, N, E for blue."""
        order = list(pacai.core.action.CARDINAL_DIRECTIONS)
        if (self.agent_index % 2 == 1):
            order = [pacai.core.action.REVERSE_CARDINAL_DIRECTIONS[action] for action in order]

        return order

    def _tie_key(self, position: pacai.core.board.Position) -> tuple[int, int]:
        """
        (row, col) as seen from our side: same for red, rotated 180 degrees for blue.
        Use it as the second sort key when picking between tiles, so ties go the same way on both colors.
        """
        if (self.agent_index % 2 == 0):
            return (position.row, position.col)

        return (self._current_board_height - 1 - position.row, self._current_board_width - 1 - position.col)

    def _distance_tie_key(self,
            origin: pacai.core.board.Position,
            tile: pacai.core.board.Position) -> tuple[float, tuple[int, int]]:
        """Sort key for the closest tile to origin: (distance, _tie_key(tile))."""
        return (self._distance(origin, tile), self._tie_key(tile))

    def get_action_full(self,
            state: pacai.core.gamestate.GameState,
            user_inputs: list[pacai.core.action.Action],
            ) -> pacai.core.agentaction.AgentAction:
        """
        If get_action() throws, play a random legal move instead.
        A crash loses the whole game. Nothing is printed because agent output gets published.
        """
        try:
            return super().get_action_full(state, user_inputs)
        except Exception:
            return pacai.core.agentaction.AgentAction(self._fallback_action(state))

    def _fallback_action(self, state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        """Random legal move that isn't STOP (STOP if that's all there is)."""
        try:
            position = state.get_agent_position(self.agent_index)
            if (position is None):
                return pacai.core.action.STOP

            moves = [action for action in state.get_legal_actions(position) if (action != pacai.core.action.STOP)]
        except Exception:
            return pacai.core.action.STOP

        if (not moves):
            return pacai.core.action.STOP

        return self.rng.choice(moves)

    @staticmethod
    def _compute_dead_end_depth(
            board: pacai.core.board.Board,
            positions: list[pacai.core.board.Position]) -> dict[pacai.core.board.Position, int]:
        """
        {tile: depth} for tiles in dead-end corridors (1 = the very end).
        Tiles not in it aren't in a dead end. Found by repeatedly removing tiles with one open neighbor.
        """
        remaining = set(positions)
        degrees = {
            position: len(board.get_neighbors(position))
            for position in positions
        }
        layer = [position for (position, degree) in degrees.items() if (degree <= 1)]
        depths: dict[pacai.core.board.Position, int] = {}
        depth = 1

        while (layer):
            next_layer = []
            for position in layer:
                if (position not in remaining):
                    continue

                remaining.remove(position)
                depths[position] = depth
                for (_, neighbor) in board.get_neighbors(position):
                    if (neighbor not in remaining):
                        continue

                    degrees[neighbor] -= 1
                    if (degrees[neighbor] <= 1):
                        next_layer.append(neighbor)

            layer = list(set(next_layer))
            depth += 1

        return depths

    def _dead_end_exit(self,
            position: pacai.core.board.Position) -> pacai.core.board.Position | None:
        """Closest tile outside this dead end, or None if we're not in one."""
        if (position not in self._dead_end_depth):
            return None

        core_positions = [point for point in self._distances if (point not in self._dead_end_depth)]
        if (not core_positions):
            return None

        return min(core_positions, key = functools.partial(self._distance_tie_key, position))

    def _interception_target(self,
            state: pacai.capture.gamestate.GameState,
            position: pacai.core.board.Position,
            invaders: dict[int, pacai.core.board.Position]) -> pacai.core.board.Position | None:
        """A home tile ahead of a visible invader on its way to our food, or None."""
        candidates: list[tuple[float, pacai.core.board.Position]] = []
        home_positions = [point for point in self._distances if (self._is_home_side(point))]

        for invader_index, invader_position in invaders.items():
            target_food = state.get_food(agent_index = invader_index)
            if (not target_food):
                continue

            # partial() instead of a lambda, since a lambda here uses the loop variable (pylint warning).
            nearest_food = sorted(
                target_food,
                key = functools.partial(self._distance_tie_key, invader_position))[:3]
            for food in nearest_food:
                invader_food_distance = self._distance(invader_position, food)
                for intercept in home_positions:
                    invader_eta = self._distance(invader_position, intercept)
                    distance_after_intercept = self._distance(intercept, food)

                    # Only use tiles on a (roughly) shortest path from the invader to the food.
                    if (distance_after_intercept >= invader_food_distance):
                        continue
                    if (invader_eta + distance_after_intercept > invader_food_distance + 1.0):
                        continue

                    our_eta = self._distance(position, intercept)
                    arrival_margin = invader_eta - our_eta
                    late_cost = max(0.0, -arrival_margin) * INTERCEPT_LATE_PENALTY
                    lead_reward = min(max(0.0, arrival_margin), 4.0) * INTERCEPT_MARGIN_REWARD
                    cost = our_eta + 0.2 * distance_after_intercept + late_cost - lead_reward
                    candidates.append((cost, intercept))

        if (not candidates):
            return None

        return min(candidates, key = lambda item: (item[0], self._tie_key(item[1])))[1]

    def _plan_boundary_entry(self,
            state: pacai.capture.gamestate.GameState,
            position: pacai.core.board.Position,
            target: pacai.core.board.Position,
            row_region: int,
            dangerous_ghosts: dict[int, pacai.core.board.Position]) -> str | None:
        """
        Which crossing (key of self._boundary_entries) to use on the way to target, or None if there are none.
        Based on path length, nearby ghosts, and the learned entry weights.
        """
        if (not self._boundary_entries):
            return None

        if ((self._planned_entry_id in self._boundary_entries)
                and (self._planned_entry_target == target)):
            return self._planned_entry_id

        route_costs: dict[str, float] = {}
        route_values: dict[str, float] = {}
        for entry_id, (home_entry, away_entry) in self._boundary_entries.items():
            cost = self._distance(position, home_entry) + 1.0 + self._distance(away_entry, target)

            if ((row_region in {0, 1}) and (self._team_row_region(home_entry) != row_region)):
                cost += 6.0

            for ghost_position in dangerous_ghosts.values():
                ghost_distance = self._distance(away_entry, ghost_position)
                if (ghost_distance <= FOOD_GHOST_ALERT_DISTANCE):
                    cost += FOOD_GHOST_DISTANCE_PENALTY * (FOOD_GHOST_ALERT_DISTANCE + 1 - ghost_distance)

            cost += FOOD_GHOST_RISK_WEIGHT * self._hidden_ghost_risk(state, away_entry)
            route_costs[entry_id] = cost

            # Learned weights for each entry (updated while we're on that route).
            route_values[entry_id] = (
                self.weights.get(f"entry_route:{entry_id}", 0.0)
                + self.weights.get(f"entry_crossing:{entry_id}", 0.0))

        best_cost = min(route_costs.values())
        candidates = [
            entry_id for (entry_id, cost) in route_costs.items()
            if (cost <= best_cost + ENTRY_EXPLORATION_WINDOW)
        ]
        exploration_rate = self.exploration_rate / (1.0 + (0.01 * self.training_epoch))
        if (self.training and (self.rng.random() < exploration_rate)):
            selected_entry = self.rng.choice(candidates)
        else:
            # Lowest cost wins. Ties go by _tie_key() of the entry's home tile.
            selected_entry = min(
                route_costs,
                key = lambda entry_id: (route_costs[entry_id] - ENTRY_Q_VALUE_WEIGHT * route_values[entry_id],
                    self._tie_key(self._boundary_entries[entry_id][0])))

        self._planned_entry_id = selected_entry
        self._planned_entry_target = target
        return selected_entry

    def _remember_boundary_action(self,
            position: pacai.core.board.Position,
            action: pacai.core.action.Action) -> None:
        """If this move crosses into enemy territory, remember which crossing it was (for the entry weights)."""
        next_position = position.apply_action(action)
        if (self._is_home_side(position) and not self._is_home_side(next_position)):
            self._active_entry_id = self._entry_by_away_position.get(next_position)
            self._planned_entry_id = None
            self._planned_entry_target = None

    @staticmethod
    def _normalize_belief(
            weights: dict[pacai.core.board.Position, float]) -> dict[pacai.core.board.Position, float]:
        """Scale to sum to 1, keeping only the MAX_BELIEF_POSITIONS biggest entries."""
        if (not weights):
            return {}

        # Keep this from growing if an opponent stays hidden a long time.
        if (len(weights) > MAX_BELIEF_POSITIONS):
            weights = dict(sorted(weights.items(), key = lambda item: item[1], reverse = True)[:MAX_BELIEF_POSITIONS])

        total = sum(weights.values())
        if (total <= 0.0):
            return {}

        return {position: weight / total for (position, weight) in weights.items()}

    def _diffuse_belief(self,
            belief: dict[pacai.core.board.Position, float],
            board: pacai.core.board.Board) -> dict[pacai.core.board.Position, float]:
        """The belief one turn later: each tile's probability spreads to itself and its neighbors."""
        propagated: dict[pacai.core.board.Position, float] = {}
        for position, probability in belief.items():
            neighbors = [next_position for (_, next_position) in board.get_neighbors(position)]
            destinations = [position, *neighbors]
            share = probability / len(destinations)
            for destination in destinations:
                propagated[destination] = propagated.get(destination, 0.0) + share

        return self._normalize_belief(propagated)

    def _update_opponent_beliefs(self,
            state: pacai.capture.gamestate.GameState,
            use_food_evidence: bool = True) -> None:
        """
        Update our guesses of where each opponent is. Called at the start of each get_action().
        self._beliefs[opponent] is {tile: probability} and self._belief_confidence[opponent] is how much we trust it.
        Visible opponents are exact. Hidden ones spread out each turn, and missing food on our side pulls the guess toward it.
        """
        visible_positions = state.get_opponent_positions(agent_index = self.agent_index)
        opponent_indexes = [
            index for index in state.get_agent_indexes()
            if (index % 2) != (self.agent_index % 2)
        ]

        for opponent_index in opponent_indexes:
            if (opponent_index in visible_positions):
                position = visible_positions[opponent_index]
                self._beliefs[opponent_index] = {position: 1.0}
                self._belief_confidence[opponent_index] = 1.0
            else:
                previous_belief = self._beliefs.get(opponent_index, {})
                if (previous_belief):
                    self._beliefs[opponent_index] = self._diffuse_belief(previous_belief, state.board)
                else:
                    start_position = state.board.get_agent_initial_position(
                        pacai.core.board.Marker(str(opponent_index)))
                    if (start_position is not None):
                        self._beliefs[opponent_index] = {start_position: 1.0}
                        self._belief_confidence[opponent_index] = INITIAL_HIDDEN_CONFIDENCE
                self._belief_confidence[opponent_index] = (
                    BELIEF_CONFIDENCE_DECAY * self._belief_confidence.get(opponent_index, 0.0))

        if (not use_food_evidence):
            return

        current_home_food = {
            food for food in state.board.get_marker_positions(pacai.pacman.board.MARKER_PELLET)
            if self._is_home_side(food)
        }
        newly_missing = self._last_home_food - current_home_food
        self._last_home_food = current_home_food
        if (not newly_missing):
            return

        evidence: dict[pacai.core.board.Position, float] = {}
        for food_position in newly_missing:
            evidence[food_position] = evidence.get(food_position, 0.0) + FOOD_LOSS_EVIDENCE_WEIGHT
            for (_, neighbor) in state.board.get_neighbors(food_position):
                evidence[neighbor] = evidence.get(neighbor, 0.0) + FOOD_NEIGHBOR_EVIDENCE_WEIGHT
        evidence = self._normalize_belief(evidence)

        for opponent_index in opponent_indexes:
            if (opponent_index in visible_positions):
                continue

            old_belief = self._beliefs.get(opponent_index, {})
            combined = {position: OLD_BELIEF_WEIGHT * probability for (position, probability) in old_belief.items()}
            for (position, probability) in evidence.items():
                combined[position] = combined.get(position, 0.0) + NEW_EVIDENCE_WEIGHT * probability
            self._beliefs[opponent_index] = self._normalize_belief(combined)
            self._belief_confidence[opponent_index] = max(
                self._belief_confidence.get(opponent_index, 0.0), FOOD_EVIDENCE_CONFIDENCE_FLOOR)

    def _likely_invaders(self,
            state: pacai.capture.gamestate.GameState) -> tuple[dict[pacai.core.board.Position, float], float]:
        """({home tile: probability an invader is there}, confidence 0-1). ({}, 0.0) means no invader."""
        visible_invaders = state.get_invader_positions(agent_index = self.agent_index)
        if (visible_invaders):
            visible_belief = {position: 1.0 for position in visible_invaders.values()}
            return self._normalize_belief(visible_belief), 1.0

        belief: dict[pacai.core.board.Position, float] = {}
        confidence = 0.0
        visible_positions = state.get_opponent_positions(agent_index = self.agent_index)
        for opponent_index, positions in self._beliefs.items():
            if (opponent_index in visible_positions):
                continue

            confidence_weight = self._belief_confidence.get(opponent_index, 0.0)
            for (position, probability) in positions.items():
                if (self._is_home_side(position)):
                    weighted_probability = probability * confidence_weight
                    belief[position] = belief.get(position, 0.0) + weighted_probability
                    confidence += weighted_probability

        if (confidence < MIN_INVADER_CONFIDENCE):
            return {}, 0.0

        return self._normalize_belief(belief), min(confidence, 1.0)

    def _defense_urgency(self,
            state: pacai.capture.gamestate.GameState,
            invader_belief: dict[pacai.core.board.Position, float],
            confidence: float) -> float:
        """How badly we need to defend, 0-1 (invader confidence, how close they are to our base, and the score)."""
        if ((not invader_belief) or (confidence <= 0.0)):
            return 0.0

        base_positions = []
        for index in state.get_agent_indexes():
            if ((index % 2) == (self.agent_index % 2)):
                base = state.board.get_agent_initial_position(pacai.core.board.Marker(str(index)))
                if (base is not None):
                    base_positions.append(base)

        board_scale = max(self._current_board_width, self._current_board_height, 1)
        if (base_positions):
            base_proximity = sum(
                probability * max(0.0, 1.0 - min(
                    self._distance(position, base) for base in base_positions) / board_scale)
                for (position, probability) in invader_belief.items())
        else:
            base_proximity = 0.0

        normalized_score = state.get_normalized_score(agent_index = self.agent_index)
        score_context = max(-1.0, min(1.0, normalized_score / 100.0))
        urgency = confidence * (0.55 + 0.35 * base_proximity + 0.10 * score_context)
        return max(0.0, min(urgency, 1.0))

    def _should_defend(self, urgency: float) -> bool:
        """
        True if we should play defense now.
        Separate enter/exit thresholds so we don't flip roles every turn.
        """
        if (self._defense_mode is None):
            self._defense_mode = (urgency >= DEFENSE_ENTER_URGENCY)
        elif (self._defense_mode):
            if (urgency <= DEFENSE_EXIT_URGENCY):
                self._defense_mode = False
        elif (urgency >= DEFENSE_ENTER_URGENCY):
            self._defense_mode = True

        return self._defense_mode

    def _hidden_ghost_risk(self,
            state: pacai.capture.gamestate.GameState,
            candidate: pacai.core.board.Position) -> float:
        """Chance (0-1) that a hidden enemy ghost is within HIDDEN_GHOST_RISK_RADIUS of the tile."""
        visible_positions = state.get_opponent_positions(agent_index = self.agent_index)
        risk = 0.0
        for opponent_index, positions in self._beliefs.items():
            if (opponent_index in visible_positions):
                continue

            for (ghost_position, probability) in positions.items():
                if (self._is_home_side(ghost_position)):
                    continue

                distance = self._distance(candidate, ghost_position)
                if (distance <= HIDDEN_GHOST_RISK_RADIUS):
                    risk += (probability * self._belief_confidence.get(opponent_index, 0.0)
                            * (HIDDEN_GHOST_RISK_RADIUS + 1 - distance) / HIDDEN_GHOST_RISK_SCALE)

        return min(risk, 1.0)

    def _food_run_capacity(self,
            start: pacai.core.board.Position,
            food_positions: set[pacai.core.board.Position],
            defenders: dict[int, pacai.core.board.Position],
            limit: int = ENDGAME_FOOD_THRESHOLD) -> int:
        """How many pellets in a row (up to limit) we can grab from start before a defender gets there."""
        remaining = set(food_positions)
        current = start
        elapsed = 0.0
        collected = 0

        while (remaining and collected < limit):
            ordered_food = sorted(remaining, key = functools.partial(self._distance_tie_key, current))
            selected_food = None
            selected_distance = 0.0
            for food in ordered_food:
                travel = self._distance(current, food)
                arrival_time = elapsed + travel
                defender_time = min(
                    (self._distance(defender, food) for defender in defenders.values()),
                    default = DISTANCE_FALLBACK)
                # A defender can get there first, so stop counting here.
                if (defender_time <= arrival_time):
                    continue
                selected_food = food
                selected_distance = travel
                break

            if (selected_food is None):
                break

            elapsed += selected_distance
            collected += 1
            current = selected_food
            remaining.remove(selected_food)

        return collected

    def _avoid_or_draw_threat(self,
            state: pacai.capture.gamestate.GameState,
            position: pacai.core.board.Position,
            legal_actions: list[pacai.core.action.Action],
            action_scores: dict[pacai.core.action.Action, float]) -> None:
        """
        Adds to action_scores to run from opponents that can eat us.
        If we're cornered, pull them away from our teammate instead.
        """
        if state.is_pacman(self.agent_index):
            threats = {
                index: opponent_position
                for index, opponent_position in state.get_nonscared_opponent_positions(
                    agent_index = self.agent_index).items()
                if state.is_ghost(index)
            }
        elif state.is_scared(self.agent_index):
            threats = dict(state.get_invader_positions(agent_index = self.agent_index))
        else:
            threats = {}

        if not threats:
            return

        next_positions = {action: position.apply_action(action) for action in legal_actions}
        next_distances = {
            action: min(self._distance(next_position, enemy) for enemy in threats.values())
            for action, next_position in next_positions.items()
        }

        current_distance = min(self._distance(position, enemy) for enemy in threats.values())
        if (state.is_scared(self.agent_index)):
            # When scared, stay a safe distance away instead of running forever.
            # Still grab food if we can eat it from here.
            food_positions = state.get_food(agent_index = self.agent_index)
            timer = state.scared_timers.get(self.agent_index, 0)
            safe_distance = min(SCARED_SAFE_DISTANCE, max(1.0, float(timer)))
            mdp_state = self.mdp_state_class(position = position, game_state = state)
            for action, next_position in next_positions.items():
                distance = next_distances[action]
                action_scores[action] = action_scores.get(action, 0.0) - (
                    SCARED_DISTANCE_WEIGHT * abs(distance - safe_distance))
                if (next_position in food_positions):
                    action_scores[action] += SCARED_FOOD_BONUS
                # The learned Q-values (scared_food / scared_safety features) count too.
                action_scores[action] += SCARED_Q_VALUE_WEIGHT * self.get_qvalue(
                    mdp_state, state, action)
            return

        dead_end_exit = self._dead_end_exit(position)
        if ((dead_end_exit is not None) and (current_distance <= DEAD_END_ALERT_DISTANCE)):
            escape_time = self._distance(position, dead_end_exit)
            opponent_time = min(
                self._distance(enemy, dead_end_exit)
                for enemy in threats.values())

            if (escape_time < opponent_time):
                # We can beat them to the exit, so go for it, even if the first step is toward them.
                for action, next_position in next_positions.items():
                    next_escape_time = self._distance(next_position, dead_end_exit)
                    progress = escape_time - next_escape_time
                    action_scores[action] = action_scores.get(action, 0.0) + (
                        DEAD_END_ESCAPE_BONUS * progress)
                return

            # They'll reach the exit first, so stall: keep as far away as we can and keep heading for the exit.
            best_distance = max(next_distances.values())
            for action, distance in next_distances.items():
                next_position = next_positions[action]
                exit_progress = escape_time - self._distance(next_position, dead_end_exit)
                action_scores[action] = action_scores.get(action, 0.0) + (
                    DEAD_END_DELAY_BONUS * (distance - best_distance)
                    + DEAD_END_EXIT_PROGRESS_BONUS * exit_progress)
            return

        if current_distance > TRAP_ALERT_DISTANCE:
            return

        # Getting out can mean stepping toward the threat first,
        # so score each move by the safest spot it leads to (minus the trip length).
        route_potential: dict[pacai.core.action.Action, float] = {}
        for action, next_position in next_positions.items():
            reachable = self._distances.get(next_position, {})
            route_potential[action] = max(
                (
                    min(self._distance(destination, enemy) for enemy in threats.values())
                    - TRAP_ROUTE_COST * route_distance
                    for destination, route_distance in reachable.items()
                ),
                default = next_distances[action])

        has_escape = any(potential > current_distance for potential in route_potential.values())

        if has_escape:
            # There's a way out, so take the move that leads to it.
            for action, potential in route_potential.items():
                action_scores[action] = action_scores.get(action, 0.0) + TRAP_ESCAPE_WEIGHT * (
                    potential - current_distance)
            return

        # No way out. Let them chase us and lead them away from our teammate.
        allies = state.get_ally_positions(agent_index = self.agent_index)
        if (not allies):
            # No teammate on the board, so baiting doesn't help. Head home and don't step onto them.
            home_targets = [point for point in self._distances if self._is_home_side(point)]
            home_target = min(
                home_targets,
                key = functools.partial(self._distance_tie_key, position),
                default = position)
            for action, next_position in next_positions.items():
                home_progress = (self._distance(position, home_target)
                    - self._distance(next_position, home_target))
                safety_progress = next_distances[action] - current_distance
                action_scores[action] = action_scores.get(action, 0.0) + (
                    DEAD_END_EXIT_PROGRESS_BONUS * home_progress
                    + TRAP_ESCAPE_WEIGHT * safety_progress)
                if (next_distances[action] == 0.0):
                    action_scores[action] -= DEAD_END_ESCAPE_BONUS
            return

        for action, next_position in next_positions.items():
            distance_to_threat = next_distances[action]
            ally_distance = min(
                (self._distance(next_position, ally) for ally in allies.values()),
                default = 0.0)
            action_scores[action] = action_scores.get(action, 0.0) + (
                TRAP_BAIT_WEIGHT * (current_distance - distance_to_threat)
                + TRAP_ALLY_SEPARATION_WEIGHT * ally_distance)

    def _select_action(self,
            state: pacai.capture.gamestate.GameState,
            action_scores: dict[pacai.core.action.Action, float],
            action_progress: dict[pacai.core.action.Action, float] | None = None) -> pacai.core.action.Action:
        """
        Best legal action from {action: score}. Turning around costs a little unless it makes progress.
        Ties go through _best_action().
        """
        legal_actions = state.get_legal_actions()
        if (not legal_actions):
            return pacai.core.action.STOP

        previous_actions = state.get_agent_actions(self.agent_index)
        reverse_action = None
        if (previous_actions):
            reverse_action = state.get_reverse_action(previous_actions[-1])

        final_scores = {}
        for action in legal_actions:
            score = action_scores.get(action, 0.0)
            if ((action == reverse_action)
                    and ((action_progress is None) or (action_progress.get(action, 0.0) <= 0.0))):
                score -= REVERSE_ACTION_PENALTY

            final_scores[action] = score

        return self._best_action(final_scores)


def _capture_rl_features(
        state: pacai.core.gamestate.GameState,
        action: pacai.core.action.Action,
        agent: pacai.core.agent.Agent | None = None,
        **kwargs: typing.Any) -> pacai.core.features.FeatureDict:
    """Features for approximate Q-learning."""
    capture_state = typing.cast(pacai.capture.gamestate.GameState, state)
    capture_agent = typing.cast(_CaptureAgent, agent)
    features: pacai.core.features.FeatureDict = pacai.core.features.FeatureDict()
    features["bias"] = 1.0

    position = capture_state.get_agent_position(capture_agent.agent_index)
    if (position is None):
        return features

    candidate_position = position.apply_action(action)
    successor = typing.cast(pacai.capture.gamestate.GameState,
        capture_state.generate_successor(action, rng = capture_agent.rng))
    next_position = successor.get_agent_position(capture_agent.agent_index)

    crossing_entry_id = None
    if (capture_agent._is_home_side(position)
            and not capture_agent._is_home_side(candidate_position)):
        crossing_entry_id = capture_agent._entry_by_away_position.get(candidate_position)

    route_entry_id = crossing_entry_id
    if ((route_entry_id is None) and not capture_agent._is_home_side(position)):
        route_entry_id = capture_agent._active_entry_id

    if (route_entry_id is not None):
        features[f"entry_route:{route_entry_id}"] = 1.0
        if (crossing_entry_id is not None):
            features[f"entry_crossing:{crossing_entry_id}"] = 1.0

    if (next_position is None):
        features["respawned"] = 1.0
        return features

    scale = max(capture_state.board.width, capture_state.board.height, 1)
    features["stopped"] = float(action == pacai.core.action.STOP)

    previous_actions = capture_state.get_agent_actions(capture_agent.agent_index)
    if (previous_actions):
        reverse_action = capture_state.get_reverse_action(previous_actions[-1])
        features["reversed"] = float(action == reverse_action)

    score_change = (successor.get_normalized_score(capture_agent.agent_index)
        - capture_state.get_normalized_score(capture_agent.agent_index))
    features["score_change"] = score_change

    if (capture_state.is_scared(capture_agent.agent_index)):
        invaders = capture_state.get_invader_positions(agent_index = capture_agent.agent_index)
        next_distance = min(
            (capture_agent._distance(next_position, invader) for invader in invaders.values()),
            default = SCARED_SAFE_DISTANCE + scale)
        safe_margin = next_distance - SCARED_SAFE_DISTANCE
        features["scared_safety"] = -abs(safe_margin) / scale
        features["scared_safe_side"] = float(safe_margin >= 0.0)
        timer = capture_state.scared_timers.get(capture_agent.agent_index, 0)
        features["scared_timer"] = min(timer, 40) / 40.0
        current_food = capture_state.get_food(agent_index = capture_agent.agent_index)
        next_food = successor.get_food(agent_index = capture_agent.agent_index)
        features["scared_food"] = float(len(next_food) < len(current_food))

    if (capture_agent.role == "offense"):
        current_food = capture_state.get_food(agent_index = capture_agent.agent_index)
        next_food = successor.get_food(agent_index = capture_agent.agent_index)
        features["food_eaten"] = float(len(next_food) < len(current_food))

        if (current_food):
            if (len(next_food) < len(current_food)):
                # Eating a pellet counts as progress even if the next one is farther.
                features["food_progress"] = 1.0
            else:
                current_distance = min(capture_agent._distance(position, food) for food in current_food)
                next_distance = min(capture_agent._distance(next_position, food) for food in next_food)
                features["food_progress"] = (current_distance - next_distance) / scale

        current_capsules = capture_state.board.get_marker_positions(pacai.pacman.board.MARKER_CAPSULE)
        next_capsules = successor.board.get_marker_positions(pacai.pacman.board.MARKER_CAPSULE)
        features["capsule_eaten"] = float(len(next_capsules) < len(current_capsules))

        if (not successor.is_ghost(capture_agent.agent_index)):
            ghosts = successor.get_nonscared_opponent_positions(agent_index = capture_agent.agent_index)
            if (ghosts):
                nearest_ghost = min(capture_agent._distance(next_position, ghost) for ghost in ghosts.values())
                features["ghost_proximity"] = 1.0 / (nearest_ghost + 1.0)
    else:
        current_invaders = capture_state.get_invader_positions(agent_index = capture_agent.agent_index)
        next_invaders = successor.get_invader_positions(agent_index = capture_agent.agent_index)
        features["home_side"] = float(successor.is_ghost(capture_agent.agent_index))
        features["invader_captured"] = float(len(next_invaders) < len(current_invaders))

        if (current_invaders):
            old_distance = min(capture_agent._distance(position, invader)
                for invader in current_invaders.values())
            if (next_invaders):
                new_distance = min(capture_agent._distance(next_position, invader)
                    for invader in next_invaders.values())
                features["invader_progress"] = (old_distance - new_distance) / scale
            else:
                features["invader_progress"] = 1.0

        if (successor.is_scared(capture_agent.agent_index) and next_invaders):
            nearest_invader = min(capture_agent._distance(next_position, invader)
                for invader in next_invaders.values())
            features["scared_invader_proximity"] = 1.0 / (nearest_invader + 1.0)

    return features


class OffensiveCaptureAgent(_CaptureAgent):
    """Goes after food, and switches to defense when an invader probably shows up."""

    def __init__(self, row_region: int = -1, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)
        self._food_target: pacai.core.board.Position | None = None
        self._row_region = row_region

    def get_action(self,
            state: pacai.core.gamestate.GameState,
            _already_updated: bool = False,
            _force_offense: bool = False) -> pacai.core.action.Action:
        state = typing.cast(pacai.capture.gamestate.GameState, state)
        if (not _already_updated):
            self.update(state)
            self._update_opponent_beliefs(state)
        position = state.get_agent_position(self.agent_index)
        if (position is None):
            # We got eaten. Pick a new target from the spawn instead of going back to the same one.
            self._food_target = None
            self._active_entry_id = None
            self._planned_entry_id = None
            self._planned_entry_target = None
            return pacai.core.action.STOP

        if (self._is_home_side(position)):
            # Back home, and that trip has been learned from.
            self._active_entry_id = None
        else:
            self._planned_entry_id = None
            self._planned_entry_target = None

        legal_actions = state.get_legal_actions()
        if (not legal_actions):
            return pacai.core.action.STOP

        invader_belief, confidence = self._likely_invaders(state)
        # Either agent can switch to defense (with the same learning state).
        # This also brings an attacker home if a real invasion starts.
        defense_urgency = self._defense_urgency(state, invader_belief, confidence)
        if ((not _force_offense) and self._should_defend(defense_urgency)):
            return DefensiveCaptureAgent._get_defensive_action(self, state)

        food_positions = state.get_food(agent_index = self.agent_index)
        if (not food_positions):
            return self._select_action(state, {})

        dangerous_ghosts = {
            opponent_index: opponent_position
            for (opponent_index, opponent_position) in state.get_nonscared_opponent_positions(
                    agent_index = self.agent_index).items()
            if state.is_ghost(opponent_index)
        }
        
        def target_cost(food: pacai.core.board.Position) -> float:
            cost = self._distance(position, food)
            if ((self._row_region in {0, 1}) and (self._team_row_region(food) != self._row_region)):
                # Each teammate prefers its own half of the board. Other food is still allowed if our half is empty.
                cost += TEAM_FOOD_REGION_PENALTY
            if (not self._is_home_side(food)):
                for ghost_position in dangerous_ghosts.values():
                    ghost_distance = self._distance(food, ghost_position)
                    if (ghost_distance <= FOOD_GHOST_ALERT_DISTANCE):
                        cost += FOOD_GHOST_DISTANCE_PENALTY * (
                            FOOD_GHOST_ALERT_DISTANCE + 1 - ghost_distance)
                cost += FOOD_GHOST_RISK_WEIGHT * self._hidden_ghost_risk(state, food)
            return cost

        endgame_food_run = len(food_positions) <= ENDGAME_TARGET_THRESHOLD
        if (endgame_food_run):
            # Near the end just go for the closest pellet, so old risk guesses don't keep us stuck.
            nearest_food = min(food_positions, key = functools.partial(self._distance_tie_key, position))
        else:
            nearest_food = min(food_positions, key = lambda food: (target_cost(food), self._tie_key(food)))
        final_food_run = len(food_positions) == 1
        if (self._food_target not in food_positions):
            self._food_target = nearest_food
        elif (endgame_food_run):
            current_target = typing.cast(pacai.core.board.Position, self._food_target)
            if ((nearest_food != current_target)
                    and (target_cost(nearest_food) + ENDGAME_TARGET_SWITCH_MARGIN
                        < target_cost(current_target))):
                self._food_target = nearest_food
        elif (target_cost(nearest_food) + FOOD_TARGET_SWITCH_MARGIN < target_cost(
                typing.cast(pacai.core.board.Position, self._food_target))):
            self._food_target = nearest_food
        target = typing.cast(pacai.core.board.Position, self._food_target)

        capsule_positions = {
            capsule for capsule in state.board.get_marker_positions(pacai.pacman.board.MARKER_CAPSULE)
            if not self._is_home_side(capsule)
        }
        closest_ghost_distance = min(
            (self._distance(position, ghost) for ghost in dangerous_ghosts.values()),
            default = GHOST_DISTANCE_FALLBACK)

        # If a ghost is close, go for a capsule if one is nearby and not guarded.
        if ((not endgame_food_run)
                and (closest_ghost_distance <= CAPSULE_GHOST_ALERT_DISTANCE) and capsule_positions):
            def capsule_cost(capsule: pacai.core.board.Position) -> float:
                ghost_distance = min(
                    (self._distance(capsule, ghost) for ghost in dangerous_ghosts.values()),
                    default = GHOST_DISTANCE_FALLBACK)
                guarded_penalty = max(0.0, CAPSULE_GUARD_RADIUS - ghost_distance) * CAPSULE_GUARD_PENALTY_WEIGHT
                return self._distance(position, capsule) + guarded_penalty

            capsule = min(capsule_positions, key = lambda capsule: (capsule_cost(capsule), self._tie_key(capsule)))
            if (capsule_cost(capsule) <= self._distance(position, target) + CAPSULE_EXTRA_TRAVEL_ALLOWANCE):
                target = capsule

        planned_entry_id = None
        if (self._is_home_side(position) and not self._is_home_side(target)):
            planned_entry_id = self._plan_boundary_entry(
                state, position, target, self._row_region, dangerous_ghosts)

        current_route_distance = self._distance(position, target)
        if ((planned_entry_id is not None) and self._is_home_side(position)):
            home_entry, away_entry = self._boundary_entries[planned_entry_id]
            current_route_distance = (self._distance(position, home_entry)
                + 1.0 + self._distance(away_entry, target))

        scores: dict[pacai.core.action.Action, float] = {}
        route_distances: dict[pacai.core.action.Action, float] = {}
        for action in legal_actions:
            next_position = position.apply_action(action)
            if ((planned_entry_id is not None) and self._is_home_side(position)):
                home_entry, away_entry = self._boundary_entries[planned_entry_id]
                if (self._is_home_side(next_position)):
                    distance_to_target = (self._distance(next_position, home_entry)
                        + 1.0 + self._distance(away_entry, target))
                elif (next_position == away_entry):
                    distance_to_target = self._distance(next_position, target)
                else:
                    distance_to_target = (self._distance(next_position, target)
                        + ENTRY_MISMATCH_PENALTY)
            else:
                distance_to_target = self._distance(next_position, target)
            route_distances[action] = distance_to_target
            score = -TARGET_DISTANCE_WEIGHT * distance_to_target

            if (next_position in food_positions):
                score += FINAL_FOOD_BONUS if final_food_run else FOOD_REWARD
            if (next_position in capsule_positions):
                score += CAPSULE_REWARD

            for ghost_position in dangerous_ghosts.values():
                if (self._is_home_side(next_position)):
                    continue

                ghost_distance = self._distance(next_position, ghost_position)
                for danger_distance, penalty in GHOST_DANGER_PENALTIES.items():
                    if (ghost_distance <= danger_distance):
                        score -= penalty
                        break

            if (not self._is_home_side(next_position)):
                score -= HIDDEN_GHOST_SCORE_PENALTY * self._hidden_ghost_risk(state, next_position)

            if (len(food_positions) <= ENDGAME_FOOD_THRESHOLD):
                remaining_after_move = food_positions - {next_position}
                capacity = self._food_run_capacity(
                    next_position, remaining_after_move, dangerous_ghosts)
                if (final_food_run):
                    score += FINAL_FOOD_BONUS * capacity
                else:
                    score += ENDGAME_FOOD_RUN_WEIGHT * capacity

            if (final_food_run and next_position in food_positions):
                # The last pellet wins the game, so don't let ghost penalties stop us
                # (the food run check above already looked at safety).
                score += FINAL_FOOD_BONUS

            scores[action] = score

        self._avoid_or_draw_threat(state, position, legal_actions, scores)
        if (endgame_food_run and (target in food_positions)):
            # Add the endgame bonus after the threat scores so it doesn't get wiped out,
            # but still skip tiles right next to a ghost.
            for action in legal_actions:
                next_position = position.apply_action(action)
                if (next_position in food_positions):
                    scores[action] += ENDGAME_PROGRESS_BONUS
                    continue

                next_threat_distance = min(
                    (self._distance(next_position, ghost) for ghost in dangerous_ghosts.values()),
                    default = DISTANCE_FALLBACK)
                if (next_threat_distance <= 1.0):
                    continue

                if ((planned_entry_id is not None) and self._is_home_side(position)):
                    home_entry, away_entry = self._boundary_entries[planned_entry_id]
                    if (self._is_home_side(next_position)):
                        next_route_distance = (self._distance(next_position, home_entry)
                            + 1.0 + self._distance(away_entry, target))
                    elif (next_position == away_entry):
                        next_route_distance = self._distance(next_position, target)
                    else:
                        next_route_distance = (self._distance(next_position, target)
                            + ENTRY_MISMATCH_PENALTY)
                else:
                    next_route_distance = self._distance(next_position, target)

                route_progress = current_route_distance - next_route_distance
                scores[action] += ENDGAME_PROGRESS_BONUS * max(0.0, route_progress)

        action_progress = {
            candidate: current_route_distance - route_distances[candidate]
            for candidate in legal_actions
        }
        action = self._select_action(state, scores, action_progress = action_progress)
        if ((action == pacai.core.action.STOP)
                and (closest_ghost_distance > TRAP_ALERT_DISTANCE)):
            progressing_actions = [
                candidate for candidate in legal_actions
                if ((candidate != pacai.core.action.STOP)
                    and (route_distances[candidate] < current_route_distance)
                    and (min(
                        (self._distance(position.apply_action(candidate), ghost)
                            for ghost in dangerous_ghosts.values()),
                        default = DISTANCE_FALLBACK) > 1.0))
            ]
            if (progressing_actions):
                # No ghost nearby, so don't sit still if there's a safe step toward the target.
                # Best score first, then the most progress.
                best_score = max(scores[candidate] for candidate in progressing_actions)
                action = self._best_action({
                    candidate: current_route_distance - route_distances[candidate]
                    for candidate in progressing_actions
                    if (scores[candidate] == best_score)
                })

        self._remember_boundary_action(position, action)
        return action


class DefensiveCaptureAgent(_CaptureAgent):
    """
    Guards our side: chases invaders and patrols the middle when it's quiet.
    Offensive agents also use _get_defensive_action() when they switch to defense.
    """

    def __init__(self, row_region: int = -1, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)
        self._food_target: pacai.core.board.Position | None = None
        self._row_region = row_region

    def _patrol_target(self) -> pacai.core.board.Position | None:
        """Home tile on the center column closest to the middle row."""
        half = self._current_board_width / 2
        patrol_col = int(half) - 1 if self.agent_index % 2 == 0 else int(half)
        center_row = (self._current_board_height - 1) / 2
        candidates = [
            position
            for position in self._distances
            if position.col == patrol_col and self._is_home_side(position)
        ]
        if not candidates:
            return None
        return min(candidates, key = lambda item: (abs(item.row - center_row), self._tie_key(item)))

    def get_action(self, state: pacai.core.gamestate.GameState) -> pacai.core.action.Action:
        state = typing.cast(pacai.capture.gamestate.GameState, state)
        self.update(state)
        self._update_opponent_beliefs(state)
        position = state.get_agent_position(self.agent_index)
        if position is None:
            return pacai.core.action.STOP

        invader_belief, confidence = self._likely_invaders(state)
        defense_urgency = self._defense_urgency(state, invader_belief, confidence)
        if (not self._should_defend(defense_urgency)):
            return OffensiveCaptureAgent.get_action(self, state, _already_updated = True)

        return self._get_defensive_action(state)

    def _get_defensive_action(self,
            state: pacai.capture.gamestate.GameState) -> pacai.core.action.Action:
        """The defense logic. Offensive agents call this too when they switch to defense."""
        position = state.get_agent_position(self.agent_index)
        if (position is None):
            return pacai.core.action.STOP

        legal_actions = state.get_legal_actions()
        if not legal_actions:
            return pacai.core.action.STOP

        invader_belief, confidence = self._likely_invaders(state)
        scared = state.is_scared(self.agent_index)
        visible_invaders = state.get_invader_positions(agent_index = self.agent_index)

        if (scared):
            timer = state.scared_timers.get(self.agent_index, 0)
            our_modifier = ((self.agent_index % 2) * 2) - 1
            food_on_our_side = state.get_food(team_modifier = -our_modifier)
            if (invader_belief and food_on_our_side):
                threat_to_food = sum(
                    probability * min(self._distance(invader, food) for food in food_on_our_side)
                    for (invader, probability) in invader_belief.items())
            else:
                threat_to_food = DISTANCE_FALLBACK

            our_food_remaining = state.food_count(agent_index = self.agent_index)
            score = state.get_normalized_score(agent_index = self.agent_index)
            should_counterattack = (
                timer >= SCARED_ATTACK_TIMER_MIN
                and threat_to_food >= SCARED_SACRIFICE_FOOD_DISTANCE + 1.0
                and ((score <= SCARED_ATTACK_SCORE_THRESHOLD)
                    or (our_food_remaining <= SCARED_ATTACK_FOOD_THRESHOLD)))
            if (should_counterattack):
                # Invaders aren't near our food, so use the scared time to attack instead.
                return OffensiveCaptureAgent.get_action(
                    self, state, _already_updated = True, _force_offense = True)

            if ((timer >= SCARED_SACRIFICE_TIMER_MIN) and visible_invaders
                    and (min(self._distance(position, invader)
                        for invader in visible_invaders.values()) <= 1.0)
                    and (threat_to_food >= SCARED_SACRIFICE_FOOD_DISTANCE)):
                # Getting eaten on purpose resets our scared timer and respawns us near base.
                # Only worth it when the invader is still far from our food.
                sacrifice_actions = [
                    action for action in state.get_legal_actions()
                    if (position.apply_action(action) in visible_invaders.values())
                ]
                if (sacrifice_actions):
                    # STOP first (like the legal action list), then the mirrored compass order.
                    order = [pacai.core.action.STOP] + self._compass_order()
                    return min(sacrifice_actions, key = order.index)

        interception_target = None
        if (visible_invaders):
            interception_target = self._interception_target(state, position, visible_invaders)
        patrol_target = DefensiveCaptureAgent._patrol_target(self)
        scores: dict[pacai.core.action.Action, float] = {}

        for action in legal_actions:
            next_position = position.apply_action(action)
            if interception_target is not None:
                score = -(SCARED_AMBUSH_WEIGHT if scared else DEFENSE_DISTANCE_WEIGHT) * self._distance(
                    next_position, interception_target)
                if (scared):
                    score -= SCARED_DEATH_PENALTY * sum(
                        1.0 for invader in visible_invaders.values()
                        if next_position == invader)
                else:
                    score += 100.0 * sum(
                        1.0 for invader in visible_invaders.values()
                        if next_position == invader)
            elif confidence > 0.0:
                if (scared):
                    expected_gap_error = sum(
                        probability * abs(self._distance(next_position, invader)
                            - SCARED_SAFE_DISTANCE)
                        for (invader, probability) in invader_belief.items())
                    score = -SCARED_DISTANCE_WEIGHT * confidence * expected_gap_error
                else:
                    expected_distance = sum(
                        probability * self._distance(next_position, invader)
                        for (invader, probability) in invader_belief.items())
                    score = -DEFENSE_DISTANCE_WEIGHT * confidence * expected_distance
                    score += 100.0 * confidence * invader_belief.get(next_position, 0.0)
            elif patrol_target is not None:
                score = -2.0 * self._distance(next_position, patrol_target)
            else:
                score = 0.0

            if not self._is_home_side(next_position):
                score -= 50.0
            scores[action] = score

        self._avoid_or_draw_threat(state, position, legal_actions, scores)
        action = self._select_action(state, scores)
        self._remember_boundary_action(position, action)
        return action
