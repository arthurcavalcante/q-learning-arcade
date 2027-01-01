"""Uso: python main.py taxi|flappy [--episodios N]"""

import argparse
import os

import gymnasium as gym

from qlearning.agent import treinar
from qlearning.flappy_env import FlappyBirdDiscreteEnv
from qlearning.utils import gravar, plotar, simular


def criar_env(jogo, **kwargs):
    if jogo == "taxi":
        return gym.make("Taxi-v3", **kwargs)
    return FlappyBirdDiscreteEnv(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jogo", choices=["taxi", "flappy"])
    parser.add_argument("--episodios", type=int, default=5000)
    args = parser.parse_args()

    Q, recompensas, epsilons = treinar(criar_env(args.jogo), episodios=args.episodios)

    pasta = f"resultados/{args.jogo}"
    os.makedirs(pasta, exist_ok=True)
    plotar(recompensas, epsilons, f"{pasta}/treino.png")

    env = gravar(criar_env(args.jogo, render_mode="rgb_array"), f"{pasta}/video")
    total, info = simular(env, Q)
    print(f"Recompensa no teste: {total:.2f} | info: {info}")


if __name__ == "__main__":
    main()
