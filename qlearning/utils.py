"""Gráficos, simulação e gravação de vídeo."""

import matplotlib.pyplot as plt
import numpy as np
from gymnasium.wrappers.record_video import RecordVideo


def gravar(env, pasta):
    return RecordVideo(env, pasta, episode_trigger=lambda episodio: True)


def simular(env, Q=None, max_passos=500):
    """Joga um episódio (ações aleatórias se Q for None) e retorna (recompensa, info)."""
    estado, info = env.reset()
    total = 0
    for _ in range(max_passos):
        acao = env.action_space.sample() if Q is None else int(np.argmax(Q[estado]))
        estado, recompensa, fim, truncado, info = env.step(acao)
        total += recompensa
        if fim or truncado:
            break
    env.close()
    return total, info


def plotar(recompensas, epsilons, arquivo=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(recompensas)
    ax1.set(title="Recompensa por episódio", ylabel="Recompensa total")
    ax2.plot(epsilons)
    ax2.set(title="Epsilon por episódio", ylabel="Epsilon", xlabel="Episódio")
    fig.tight_layout()
    if arquivo:
        fig.savefig(arquivo)
    else:
        plt.show()
