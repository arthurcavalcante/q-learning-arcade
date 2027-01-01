"""Ambiente Flappy Bird com estados discretos."""

from typing import Optional, Tuple

import gymnasium
import numpy as np
from flappy_bird_gymnasium import FlappyBirdEnv
from flappy_bird_gymnasium.envs.constants import (
    PLAYER_HEIGHT, PLAYER_MAX_VEL_Y, PLAYER_WIDTH, PIPE_HEIGHT, PIPE_WIDTH,
)

quantizations = {
    'v_dist': [-.15, -.05, 0, .05, .15, .3],
    'h_dist': [.2],
}

# histórico de (v_dist, player_y, vel_y, h_dist), usado para análise
dists = []


class FlappyBirdDiscreteEnv(FlappyBirdEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        screen_size: Tuple[int, int] = (288, 512),
        pipe_gap: int = 100,
        bird_color: str = "yellow",
        pipe_color: str = "green",
        render_mode: Optional[str] = None,
        background: Optional[str] = "day",
        score_limit: Optional[int] = None,
        debug: bool = False,
    ) -> None:
        super().__init__(screen_size, False, True, False, pipe_gap, bird_color,
                         pipe_color, render_mode, background, score_limit, debug)
        # 7 faixas de distância vertical x 2 de distância horizontal
        self.observation_space = gymnasium.spaces.Discrete(7 * 2)

    def _get_observation_features_raw(self):
        up_pipe = low_pipe = None
        h_dist = 0
        pipes = sorted(zip(self._upper_pipes, self._lower_pipes),
                       key=lambda x: x[0]["x"])

        for up_pipe, low_pipe in pipes:
            h_dist = (low_pipe["x"] + PIPE_WIDTH / 2
                      - (self._player_x - PLAYER_WIDTH / 2))
            h_dist += 5  # compensa a hit-box imprecisa
            if h_dist >= 0:
                break

        upper_pipe_y = up_pipe["y"] + PIPE_HEIGHT
        lower_pipe_y = low_pipe["y"]
        v_dist = (upper_pipe_y + lower_pipe_y) / 2 - (self._player_y + PLAYER_HEIGHT / 2)

        return (
            h_dist / self._screen_width,
            v_dist / self._screen_height,
            self._player_vel_y / PLAYER_MAX_VEL_Y,
            self._player_y / self._screen_height,
        )

    def _get_observation_features(self):
        h_dist, v_dist, _, _ = self._get_observation_features_raw()
        v_bin = np.digitize(v_dist, bins=quantizations['v_dist'])
        h_bin = np.digitize(h_dist, bins=quantizations['h_dist'])
        state = int(v_bin + h_bin * (len(quantizations['v_dist']) + 1))
        return state, None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._player_x = int(self._screen_width * .2)
        self._player_y = int((self._screen_height - PLAYER_HEIGHT) / 2)
        obs, _ = self._get_observation()
        return obs, {"score": self._score}

    def step(self, action):
        observation, reward, done, truncated, info = super().step(action)
        h_dist, v_dist, vel_y, player_y = self._get_observation_features_raw()

        if 0.05 <= v_dist <= 0.15:
            reward = 0
        elif 0.15 <= v_dist:
            reward = -0.05

        if action == 1 and vel_y < .1:
            reward = -0.1

        dists.append((v_dist, player_y, vel_y, h_dist))
        return observation, reward, done, truncated, info
