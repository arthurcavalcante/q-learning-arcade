"""Q-learning tabular com exploração epsilon-greedy."""

import numpy as np


def treinar(env, episodios=5000, alpha=0.1, gamma=0.99, epsilon=1.0,
            epsilon_min=0.01, decaimento=0.999, max_passos=1000, seed=42):
    """Treina o agente e retorna (Q, recompensas, epsilons)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    recompensas, epsilons = [], []

    for episodio in range(episodios):
        estado, _ = env.reset(seed=seed if episodio == 0 else None)
        total = 0

        for _ in range(max_passos):
            if rng.random() < epsilon:
                acao = int(rng.integers(env.action_space.n))
            else:
                acao = int(np.argmax(Q[estado]))

            proximo, recompensa, fim, truncado, _ = env.step(acao)
            futuro = 0 if fim else np.max(Q[proximo])
            Q[estado, acao] += alpha * (recompensa + gamma * futuro - Q[estado, acao])
            estado = proximo
            total += recompensa

            if fim or truncado:
                break

        recompensas.append(total)
        epsilons.append(epsilon)
        epsilon = max(epsilon_min, epsilon * decaimento)

    return Q, recompensas, epsilons
