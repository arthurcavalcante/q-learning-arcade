# 🎮 Q-Learning | Taxi & Flappy Bird

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29-0081A5?style=for-the-badge)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

### 🧠 Aprendizado por reforço com uma tabela Q.

[Sobre](#sobre) · [Como executar](#executar) · [Flappy Bird](#flappy) · [Testes](#testes)

</div>

---

<a name="sobre"></a>

## 📖 Sobre o projeto

Agentes que aprendem por tentativa e erro com **Q-learning tabular** e exploração *epsilon-greedy* em dois ambientes: `Taxi-v3` e um Flappy Bird com estados discretizados.

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$$

Parâmetros padrão: 5000 episódios, α = 0,1, γ = 0,99 e ε de 1,0 até 0,01.

---

<a name="executar"></a>

## 🚀 Como executar

```bash
git clone https://github.com/arthurcavalcante/qlearning-taxi-flappybird.git
cd qlearning-taxi-flappybird
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py taxi
python main.py flappy
```

O gráfico de treino e o vídeo são salvos em `resultados/`.

No Colab, abra `notebooks/qlearning_colab.ipynb` e execute as células em ordem.

---

<a name="flappy"></a>

## 🐦 Flappy Bird

| Item | Definição |
| --- | --- |
| Estado | 7 faixas de distância vertical × 2 de distância horizontal (14 estados). |
| Ações | Não fazer nada ou bater as asas. |
| Recompensa | Ajustada pela altura em relação ao vão; pulos com velocidade vertical abaixo de 0,1 recebem -0,1. |

**Limitação:** o ajuste de recompensa pode substituir a recompensa original do ambiente, inclusive a penalidade por colisão e o ponto por passar um cano.

---

## 📂 Estrutura

| Caminho | Responsabilidade |
| --- | --- |
| `qlearning/flappy_env.py` | Ambiente discreto. |
| `qlearning/agent.py` | Treinamento. |
| `qlearning/utils.py` | Vídeo, simulação e gráficos. |
| `main.py` | Execução pelo terminal. |
| `notebooks/` | Versão para o Colab. |
| `tests/` | Testes. |

---

<a name="testes"></a>

## 🧪 Testes

```bash
python -m unittest discover -s tests -v
```

---

## 👨‍💻 Autor

**Arthur Cavalcante** · [@arthurcavalcante](https://github.com/arthurcavalcante)
