import unittest

import gymnasium as gym

from qlearning.agent import treinar
from qlearning.flappy_env import FlappyBirdDiscreteEnv


class TestQLearning(unittest.TestCase):
    def test_tabela_do_taxi(self):
        Q, recompensas, _ = treinar(gym.make("Taxi-v3"), episodios=5)
        self.assertEqual(Q.shape, (500, 6))
        self.assertEqual(len(recompensas), 5)

    def test_estados_do_flappy(self):
        env = FlappyBirdDiscreteEnv()
        estado, _ = env.reset(seed=0)
        for _ in range(30):
            self.assertTrue(env.observation_space.contains(estado))
            estado, _, fim, _, _ = env.step(env.action_space.sample())
            if fim:
                break


if __name__ == "__main__":
    unittest.main()
