# %% [markdown]
# # Sample Average Approximation - Picking a Penalty Taker
#
# ## Problem description
# A football manager must choose one of $n$ players to take penalties. Player $x$ scores each penalty independently with probability $p_x$, and the manager wants the player with the highest scoring chance. The manager does not know $p_x$, only how each player did in practice.
#
# In this example all three players truly score $75\%$ of the time. Every player is therefore optimal, and the best achievable scoring chance is $0.75$. Because the truth is known, we can measure exactly how wrong sample average approximation (SAA) is.
#
# ## Problem formulation
#
# The model variables are the following:
# * $\xi_x \in \{0, 1\}$: Random outcome of a penalty by player $x \in \{1, \dots, n\}$, with $\xi_x = 1$ for a goal, so $\mathbb{E}[\xi_x] = p_x$.
# * $f(x, \xi) = \xi_x$: Reward from choosing player $x$ when the outcome is $\xi$.
# * $y_x \in \{0, 1\}$: Decision variable, equal to $1$ if player $x$ takes the penalty.
#
# The true (stochastic) problem is:
#
# $z^* = \max \sum_{x=1}^n \mathbb{E}[f(x, \xi)] \, y_x = \max \sum_{x=1}^n p_x y_x$,
#
# subject to:
#
# $\sum_{x=1}^n y_x = 1,$
#
# $y_x \in \{0, 1\}, \quad \forall x \in \{1, \dots, n\}.$
#
# Since $p_x$ is unknown, the expectation cannot be evaluated and must be approximated from data.
#
# ## Required packages

# %%
import numpy as np
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import t

# Plot colours
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#8c8c8c"
LIGHT_GREY = "#e3e3e3"

# %% [markdown]
# ## Data generation
#
# A **scenario** $\xi^i = (\xi^i_1, \dots, \xi^i_n) \in \{0, 1\}^n$ is the outcome of practice shot $i$ for every player. The **scenario set** $\{\xi^1, \dots, \xi^N\}$ is $N$ independent scenarios: every player takes $N$ practice penalties.
#
# The following code generates a scenario set as an array `shots` of shape `(n_players, n_scenarios)`, where column $i$ is scenario $\xi^i$. The values of `p` and `n_scenarios` can be changed.

# %%
# True scoring chances p_x (unknown to the manager)
p = np.array([0.75, 0.75, 0.75])
n_players = len(p)
z_star = p.max()

# N: number of scenarios (practice shots per player)
n_scenarios = 10

rng = np.random.default_rng(2026)


def simulate_shots(p, n_scenarios, rng):
    """Return an (n_players x n_scenarios) array with 1 for a goal and 0 for a miss."""
    return (rng.random((len(p), n_scenarios)) < p[:, None]).astype(int)


shots = simulate_shots(p, n_scenarios, rng)


# %% [markdown]
# The following code provides a preview of the scenario set.

# %%
def plot_scenarios(shots):
    n_players, n_scenarios = shots.shape
    fig, ax = plt.subplots(figsize=(0.45 * n_scenarios + 2.5, 0.55 * n_players + 1.2))
    ax.imshow(shots, cmap=ListedColormap([LIGHT_GREY, BLUE]), vmin=0, vmax=1)

    # White gaps between cells
    ax.set_xticks(np.arange(-0.5, n_scenarios), minor=True)
    ax.set_yticks(np.arange(-0.5, n_players), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(np.arange(n_scenarios), [f"$\\xi^{{{i + 1}}}$" for i in range(n_scenarios)])
    ax.set_yticks(np.arange(n_players), [f"Player {x + 1}" for x in range(n_players)])
    for x in range(n_players):
        ax.text(n_scenarios - 0.2, x, f"  {shots[x].sum()}/{n_scenarios}", va="center")
    ax.legend(
        handles=[Patch(color=BLUE, label="Goal"), Patch(color=LIGHT_GREY, label="Miss")],
        loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False,
    )
    ax.set_title("Scenario set")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.show()


plot_scenarios(shots)


# %% [markdown]
# ## Exercise 1: The sample average approximation
#
# SAA replaces each expectation with its average over the scenario set:
#
# $\hat{f}_N(x) = \frac{1}{N} \sum_{i=1}^N f(x, \xi^i) = \frac{1}{N} \sum_{i=1}^N \xi^i_x$,
#
# which is player $x$'s practice scoring rate. For a fixed player this estimate is unbiased: $\mathbb{E}[\hat{f}_N(x)] = p_x$. The SAA problem then optimises the sample average instead of the expectation:
#
# $z_N = \max \frac{1}{N} \sum_{i=1}^N \sum_{x=1}^n \xi^i_x \, y_x$,
#
# subject to:
#
# $\sum_{x=1}^n y_x = 1,$
#
# $y_x \in \{0, 1\}, \quad \forall x \in \{1, \dots, n\}.$
#
# Its optimal solution $\hat{x}_N$ is the chosen player and its optimal value is $z_N = \max_x \hat{f}_N(x)$.
#
# ### Task 1a: Sample averages
#
# Compute $\hat{f}_N(x)$ for every player from `shots` and store the result in an array `sample_rates`.

# %%
# Your code here

# %% [markdown]
# ### Task 1b: Solve the SAA problem
#
# Build and solve the SAA problem with the Gurobi API for Python, writing the objective as a sum over scenarios. Store the chosen player index in `chosen` and the optimal value in `z_N`, then compare $z_N$ with the chosen player's true scoring chance $p_{\hat{x}_N}$.

# %%
# Your code here

# %% [markdown]
# The following code plots the sample averages and the SAA choice.

# %%
def plot_saa_choice(sample_rates, chosen, z_star):
    players = [f"Player {x + 1}" for x in range(len(sample_rates))]
    colours = [BLUE if x == chosen else LIGHT_GREY for x in range(len(sample_rates))]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(players, sample_rates, color=colours, width=0.5)
    ax.axhline(z_star, color=GREY, linestyle="--", linewidth=2, label=f"True optimum $z^*$ = {z_star}")
    ax.bar(0, 0, color=BLUE, label=r"SAA choice $\hat{x}_N$")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Sample average $\hat{f}_N(x)$")
    ax.set_title(f"SAA claims {sample_rates[chosen]:.2f}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.show()


plot_saa_choice(sample_rates, chosen, z_star)

# %% [markdown]
# ## Discussion: Why the SAA value is optimistic
#
# Each $\hat{f}_N(x)$ is an unbiased estimate, but SAA reports the **largest** of them, and the optimiser picks the player whose practice noise was most favourable. Since the maximum is convex, Jensen's inequality gives
#
# $\mathbb{E}[z_N] = \mathbb{E}\left[\max_x \hat{f}_N(x)\right] \geq \max_x \mathbb{E}[\hat{f}_N(x)] = z^*.$
#
# With $N = 10$, one player has roughly a $53\%$ chance of beating $75\%$ in practice, but the chance that *at least one* of three does is about $89\%$. So SAA usually claims more than $0.75$, even though every player is equally good. For a minimisation problem the inequality flips, and the SAA value is too low: either way it is too optimistic.
#
# A single run cannot show this bias. Rerun the notebook with a different seed and $z_N$ will sometimes fall below $0.75$. The bias is a statement about $\mathbb{E}[z_N]$, so measuring it needs replications (Exercise 2).
#
# ## Discussion: Out-of-sample evaluation
#
# The chosen player $\hat{x}_N$ is a real decision with true value $v(\hat{x}_N) = p_{\hat{x}_N}$, which can never beat $z^*$. In practice $p$ is unknown, so the decision is evaluated on $N'$ **fresh** scenarios that played no part in choosing it:
#
# $\hat{v}_{N'}(\hat{x}_N) = \frac{1}{N'} \sum_{j=1}^{N'} f(\hat{x}_N, \xi'^j).$
#
# Because the fresh scenarios did not influence the choice, this estimate is unbiased, which gives the sandwich
#
# $\mathbb{E}[\hat{v}_{N'}(\hat{x}_N)] \leq z^* \leq \mathbb{E}[z_N].$
#
# SAA can therefore make two separate errors: a **wrong decision** (picking a worse player, seen out of sample) and an **overstated value** (the in-sample bias). In this example every player is optimal, so only the second can happen. Exercise 2 adds an instance where the players differ.
#
# ## Exercise 2: Replications and sample size
#
# In practice, $z^*$ is bounded by solving $M$ independent SAA problems (Mak, Morton and Wood, 1999). Their mean $\bar{U}$ estimates $\mathbb{E}[z_N]$, and with sample standard deviation $s_U$ an approximate $(1 - \alpha)$ upper confidence bound on $z^*$ is
#
# $\bar{U} + t_{\alpha, M-1} \frac{s_U}{\sqrt{M}}.$
#
# The following code sets up the experiment, including a second instance where the players differ.

# %%
instances = {
    "Equal": np.array([0.75, 0.75, 0.75]),
    "Unequal": np.array([0.70, 0.75, 0.80]),
}
n_replications = 2000   # M
n_eval = 10000          # N': fresh scenarios for out-of-sample evaluation
alpha = 0.05
N_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


# %% [markdown]
# ### Task 2a: A fast SAA solver
#
# We now need to solve thousands of SAA problems. Write a function `solve_saa(shots, rng)` that returns `(chosen, z_N)` by enumerating the players rather than calling Gurobi, breaking ties between players at random. Check that it agrees with your Gurobi solution from Exercise 1.

# %%
# Your code here

# %% [markdown]
# ### Task 2b: Replicate
#
# For each instance with $N = 10$, solve `n_replications` SAA problems. For each, record $z_N$ and an out-of-sample estimate of the chosen player from `n_eval` fresh shots. Report the mean in-sample value, the upper confidence bound using only the first $20$ replications, $z^*$, the mean out-of-sample value, and the share of runs that pick a truly best player.

# %%
# Your code here

# %% [markdown]
# ### Task 2c: Increase $N$
#
# For the unequal instance and each $N$ in `N_values`, solve `n_replications` SAA problems. Store the mean in-sample value $\mathbb{E}[z_N]$ in `in_sample` and the mean true value $\mathbb{E}[p_{\hat{x}_N}]$ of the chosen player in `true_value`. How large must $N$ be for the bias to fall below $0.01$?

# %%
# Your code here

# %% [markdown]
# The following code plots both values against $N$.

# %%
def plot_convergence(N_values, in_sample, true_value, z_star):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(z_star, color=GREY, linestyle="--", linewidth=2, label=f"True optimum $z^*$ = {z_star}")
    ax.plot(N_values, in_sample, color=BLUE, linewidth=2, marker="o", markersize=5, label="In-sample $E[z_N]$")
    ax.plot(N_values, true_value, color=ORANGE, linewidth=2, marker="o", markersize=5,
            label=r"True value $E[v(\hat{x}_N)]$")
    ax.set_xscale("log")
    ax.set_xlabel("Number of scenarios $N$ (log scale)")
    ax.set_ylabel("Scoring chance")
    ax.set_title("Both SAA errors shrink as N grows")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    plt.show()


plot_convergence(N_values, in_sample, true_value, instances["Unequal"].max())

# %% [markdown]
# ## Summary
#
# Each sample average is unbiased for a fixed decision, but optimising over noisy estimates makes the SAA value optimistic. The SAA value tells you how lucky the sample was, not how good the decision is, so always re-evaluate the chosen decision on fresh scenarios.
