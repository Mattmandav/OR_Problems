# %% [markdown]
# # Two-Stage Stochastic Programming - Picking a Penalty Roster
#
# ## Problem description
# Before a match, a football manager must name a roster of $R = 5$ penalty takers from a squad of $n = 10$. Two things are uncertain when the roster is named:
# * **Which goalkeeper plays.** The opponent has three keepers, and each reads penalties differently.
# * **Which players are fit.** Each player is fit on the day with some probability.
#
# On match day both become known, and the manager sends the best fit player on the roster to face the keeper. If no rostered player is fit, the team cannot score.
#
# This is a **two-stage** decision. The roster is chosen *here and now*, before the uncertainty is revealed (first stage). The penalty taker is chosen *after* it is revealed (second stage, or recourse). The question is which roster gives the best expected scoring chance.
#
# The scoring chance $p_{ik}$ of player $i$ against keeper $k$ is treated as known. In practice it would be estimated from data, and the [sample average approximation workshop](../sample_average_approximation) shows that optimising over estimated values adds an optimistic bias of its own.
#
# ## Problem formulation
#
# The model data are the following:
# * $p_{ik} \in [0, 1]$: Scoring chance of player $i \in \{1, \dots, n\}$ against keeper $k \in \{1, 2, 3\}$.
# * $\pi_k$: Probability that keeper $k$ plays.
# * $a_i$: Probability that player $i$ is fit.
# * $\xi = (k, \phi)$: A scenario, made up of the keeper $k$ who plays and the fitness vector $\phi \in \{0, 1\}^n$, with $\phi_i = 1$ if player $i$ is fit.
#
# The first-stage decision $x_i \in \{0, 1\}$ equals $1$ if player $i$ is on the roster. The two-stage problem is
#
# $\max \; \mathbb{E}_\xi[Q(x, \xi)]$,
#
# subject to:
#
# $\sum_{i=1}^n x_i = R, \quad x_i \in \{0, 1\}, \quad \forall i \in \{1, \dots, n\}.$
#
# The second-stage (recourse) value $Q(x, \xi)$ is the best scoring chance available once the scenario is known. With $y_i = 1$ if player $i$ takes the penalty:
#
# $Q(x, \xi) = \max \sum_{i=1}^n p_{ik} \, y_i$,
#
# subject to:
#
# $\sum_{i=1}^n y_i \leq 1,$
#
# $y_i \leq \phi_i x_i, \quad \forall i \in \{1, \dots, n\},$
#
# $y_i \in \{0, 1\}, \quad \forall i \in \{1, \dots, n\}.$
#
# ## Required packages

# %%
import numpy as np
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

# Plot colours
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#8c8c8c"

# %% [markdown]
# ## Data generation
#
# Each player has a base skill, a preferred foot and a fitness probability. Keeper A reads left-footers well, keeper B reads right-footers well, and keeper C is strong against everyone. Keeper A is the opponent's first choice.

# %%
n_players = 10
roster_size = 5         # R
keepers = ["A", "B", "C"]
n_keepers = len(keepers)

# pi_k: probability that each keeper plays
pi = np.array([0.5, 0.3, 0.2])

data_rng = np.random.default_rng(2030)
skill = data_rng.uniform(0.68, 0.82, n_players)      # base scoring chance
right_footed = data_rng.choice([0, 1], n_players)    # 1 = right-footed, 0 = left-footed
a = data_rng.uniform(0.5, 0.9, n_players)            # a_i: probability of being fit

# p_ik: scoring chance of player i against keeper k
P = np.empty((n_players, n_keepers))
P[:, 0] = skill - 0.15 * (1 - right_footed) + 0.075 * right_footed          # keeper A reads left-footers
P[:, 1] = skill - 0.15 * right_footed + 0.075 * (1 - right_footed) - 0.02   # keeper B reads right-footers
P[:, 2] = skill - 0.08                                                      # keeper C is strong against everyone


# %% [markdown]
# The following code generates scenarios. Each scenario draws the keeper from $\pi$ and each player's fitness independently from $a_i$. There are $3 \times 2^{10} = 3072$ possible scenarios, too many for a comfortable extensive form, so we sample them.

# %%
def sample_scenarios(n_scenarios, rng):
    """Return (keeper index per scenario, boolean fitness array of shape (n_scenarios, n_players))."""
    keeper = rng.choice(n_keepers, size=n_scenarios, p=pi)
    fit = rng.random((n_scenarios, n_players)) < a
    return keeper, fit


rng = np.random.default_rng(2026)


# %% [markdown]
# The following code provides a preview of the data.

# %%
def plot_squad(P, a, right_footed):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(P, cmap="Blues", vmin=0.4, vmax=0.95, aspect="auto")
    for i in range(P.shape[0]):
        for k in range(P.shape[1]):
            ax.text(k, i, f"{P[i, k]:.2f}", ha="center", va="center",
                    color="white" if P[i, k] > 0.75 else "black")
    ax.set_xticks(range(n_keepers), [f"Keeper {k}\n($\\pi$ = {pi[j]:.1f})" for j, k in enumerate(keepers)])
    ax.set_yticks(range(n_players),
                  [f"Player {i + 1} ({'R' if right_footed[i] else 'L'}, fit {a[i]:.0%})" for i in range(n_players)])
    ax.set_title("Scoring chance $p_{ik}$")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.show()


plot_squad(P, a, right_footed)

# %% [markdown]
# ## Exercise 1: Picking one player
#
# With a roster of $R = 1$ there is no second-stage choice: the one player takes the penalty if fit, and the team cannot score otherwise. Because fitness and the keeper are independent, the expected scoring chance of player $i$ is
#
# $a_i \sum_{k} \pi_k \, p_{ik}.$
#
# ### Task 1a
#
# Compute the expected scoring chance of every player, first ignoring fitness ($\sum_k \pi_k p_{ik}$) and then including it. Which player would you pick in each case?

# %%
# Your code here

# %% [markdown]
# ## Exercise 2: Picking a roster
#
# ### Task 2a: When the roster is easy
#
# Suppose every player is always fit, so the keeper is the only uncertainty. Which players must be on the optimal roster? Do the other slots matter?

# %%
# Your code here

# %% [markdown]
# ### Task 2b: The extensive form
#
# Replace the expectation with an average over $S$ sampled scenarios $\xi^s = (k^s, \phi^s)$. Adding a copy $y_{is}$ of the second-stage variables for every scenario gives one MIP, the **extensive form**:
#
# $\max \frac{1}{S} \sum_{s=1}^S \sum_{i=1}^n p_{i k^s} \, y_{is}$,
#
# subject to:
#
# $\sum_{i=1}^n x_i = R,$
#
# $\sum_{i=1}^n y_{is} \leq 1, \quad \forall s \in \{1, \dots, S\},$
#
# $y_{is} \leq \phi^s_i x_i, \quad \forall i \in \{1, \dots, n\}, \; s \in \{1, \dots, S\},$
#
# $x_i, y_{is} \in \{0, 1\}.$
#
# Write a function `solve_roster_saa(keeper, fit, roster_size, verbose=True)` that builds and solves this model with the Gurobi API for Python and returns the roster (a list of player indices) and the optimal value. Solve it for $S = 150$ scenarios. This size keeps the model within the limits of the size-limited licence that comes with `gurobipy`.

# %%
n_scenarios = 150
keeper_sample, fit_sample = sample_scenarios(n_scenarios, rng)


# %%
# Your code here

# %% [markdown]
# ### Task 2c: Evaluate a roster
#
# Given a roster and the scenario, the second stage is easy to solve directly: send the fit rostered player with the highest $p_{ik}$. Write a function `evaluate_roster(roster, keeper, fit)` that returns the average of $Q(x, \xi)$ over a set of scenarios, without calling Gurobi. Use it to evaluate the SAA roster on $100\,000$ fresh scenarios and compare this out-of-sample value with the in-sample value.

# %%
# Your code here

# %% [markdown]
# ## Discussion: What is the stochastic model worth?
#
# Two standard measures compare the two-stage solution with simpler alternatives. Write $SP$ for the optimal expected value of the two-stage (stochastic) problem.
#
# **Value of the stochastic solution (VSS).** A natural shortcut is to replace the uncertainty with its expectation and solve a deterministic problem. Here that problem decides only one player, so in practice it becomes "rank the players by expected value $a_i \sum_k \pi_k p_{ik}$ and take the top $R$": the roster on paper. Its true expected value is written $EEV$, and
#
# $VSS = SP - EEV \geq 0$
#
# measures what is lost by ignoring how the roster hedges: specialists for each keeper, and backups for injuries.
#
# **Expected value of perfect information (EVPI).** If the manager knew the keeper and the fitness before naming the roster, they would simply pick the best fit player in the squad. The average of that over scenarios is the wait-and-see value $WS$, and
#
# $EVPI = WS - SP \geq 0$
#
# is the most the manager should pay to learn the line-up and fitness early.
#
# For a maximisation problem these fit together as $EEV \leq SP \leq WS$. In this example, naming the whole squad ($R = n$) gives exactly $WS$, because the second stage can then choose from everyone.
#
# ## Exercise 3: VSS, EVPI and roster size
#
# ### Task 3a
#
# Using the evaluation scenarios from Task 2c, compute $EEV$ (the roster on paper), $SP$ (estimated by the SAA roster's out-of-sample value), $WS$, $VSS$ and $EVPI$. Which players differ between the roster on paper and the SAA roster, and why?

# %%
# Your code here

# %% [markdown]
# ### Task 3b
#
# For each roster size $R = 1, \dots, 10$, solve the extensive form on `keeper_sample, fit_sample` (with `verbose=False`) and evaluate the roster out of sample. Store the values in an array `values_by_size`. How does the value change with $R$, and how does $R = 1$ compare with Exercise 1?

# %%
# Your code here

# %% [markdown]
# The following code plots the value of the roster against its size.

# %%
def plot_roster_size(sizes, values_by_size, WS, EEV, roster_size):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(WS, color=GREY, linestyle="--", linewidth=2, label=f"Wait-and-see WS = {WS:.3f}")
    ax.plot(sizes, values_by_size, color=BLUE, linewidth=2, marker="o", markersize=5, label="Two-stage roster")
    ax.scatter([roster_size], [EEV], s=70, color=ORANGE, zorder=3, label=f"Roster on paper (R = {roster_size})")
    ax.set_xticks(sizes)
    ax.set_xlabel("Roster size $R$")
    ax.set_ylabel("Expected scoring chance")
    ax.set_title("Value of recourse grows with the roster")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    plt.show()


plot_roster_size(sizes, values_by_size, WS, EEV, roster_size)

# %% [markdown]
# ## Summary
#
# A two-stage stochastic programme separates decisions made before the uncertainty is revealed (the roster) from decisions made after (the penalty taker). The first-stage decision is valuable because of the flexibility it leaves for the second stage. Sampling scenarios and solving the extensive form is SAA applied to a two-stage problem, so the in-sample value is optimistic and the chosen roster should be evaluated on fresh scenarios. VSS measures what the stochastic model gains over planning for the average case, and EVPI measures what perfect information would add.
