# Reinforcement Learning Basics — Lecture Summary

CS 185/285 · UC Berkeley · Instructor: Sergey Levine · Lecture 4

## 1. Lecture overview

This lecture introduces the mathematical foundations and algorithmic structure of Reinforcement Learning (RL).

The central question is:

How can an agent learn to make decisions that maximize long-term rewards through interactions with an environment?

The lecture develops this idea through five major topics:

| Part | Topic                           | Key question                                                     |
| ---- | ------------------------------- | ---------------------------------------------------------------- |
| 1    | Markov Decision Process (MDP)   | How do we mathematically describe sequential decision-making?    |
| 2    | RL Objective                    | What exactly are we optimizing?                                  |
| 3    | Anatomy of an RL Algorithm      | What are the fundamental components of an RL algorithm?          |
| 4    | Value Functions and Q-functions | How can we estimate long-term rewards?                           |
| 5    | Types of RL Algorithms          | What are the different approaches to learning an optimal policy? |

The most important conceptual takeaway is that most RL algorithms can be understood through three fundamental operations:

1\. Generate Samples: 
Run the current policy and collect experience

2\. Estimate Return / Fit a Model

Evaluate outcomes using rewards, value functions, or learned dynamics

3\. Improve the Policy

Update the agent's decision-making strategy

Repeat the learning cycle

This framework will help you understand almost every major RL algorithm introduced later in the course.







## Part 1 - Markov Decision Process (MDP)

state: The first concept to be introduced is called state, which describes the status of the agent with respect to the environment.



### 2.1 Markov Chain: The foundation

Before introducing actions, we need to understand how to describe a dynamical system probabilistically.

Markov Chain： The most basic probabilistic model of a dynamical system
A Markov Chain is a stochastic process in which the next state depends only on the current state, not the entire history.
- No actions
- Only state

The Markov property is:

\[ P(s_{t+1}\mid s_t,s_{t-1},\ldots,s_1) = P(s_{t+1}\mid s_t) \]

In conditional independence notation:

\[ s_{t+1}\perp s_{t-1}\mid s_t \]

A Markov Chain consists of:

\[ \boxed{\mathcal M=(\mathcal S,\mathcal T)} \]
- \(\mathcal S\): State space.
- \(\mathcal T\): Transition operator.
- \(P(s_{t+1}\mid s_t)\): State transition probability.

[Dynamic colour dynamics: markov decision processes for fashion inventory management | Annals of Operations Research | Springer Nature Link](https://images.openai.com/static-rsc-4/JLJ-ovWfGfT-0b2c11JF1KKxI5eSU6lDksnoeAx7K58pc-Bwo1m7c7CSbBLB63QOz9Okgx6Fs8-uDvWaqlzA9OzsSUXg6-D23niGibQfXFi128Rupfk9htREPZYS2shz3U__OtW31cf_y38pZjX7ooxL7mmm2vQKcj5UVVjGVFc?purpose=inline)


\[p(s_{t+1}) = \sum_{s_t} p(s_{t+1}\mid s_t)p(s_t)\] 
\( p(s_t)\): current state marginal


\[ \mu_t  =  \begin{bmatrix} \\
 p(s_t=1) \\
 p(s_t=2) \\
 \vdots\ \\
 \end{bmatrix} \\
 \]

#### The transition probability: Probability theory and linear algebra

Transition matrix: 

For a discrete state space, we can represent transitions using a matrix:

\[ T_{ij}=P(s_{t+1}=i\mid s_t=j) \]

Let \(\mu_t\) represent the probability distribution over states at time \(t\).

Then:

\[ \boxed{\mu_{t+1}=T\mu_t} \]

This is an important connection between probability theory and linear algebra.

Instead of tracking individual state transitions, we can propagate the entire probability distribution using matrix multiplication.

### 2.2 Markov Decision Process

A Markov Chain describes state transitions without decisions.

However, reinforcement learning requires an agent to choose actions.

#### Sets
We introduce two additional elements:

\[ \boxed{\mathcal M=(\mathcal S,\mathcal A,\mathcal T,r)} \]

| Component                                              | Meaning             |
| ------------------------------------------------------ | ------------------- |
| \(\mathcal S\)                                       | State space         |
| \(\mathcal A\)                                       | Action space        |
| \(\mathcal T\)                                       | Transition operator |
| \(r:\mathcal S\times\mathcal A\rightarrow\mathbb R\) | Reward function     |


#### Model

These are three different sources of stochasticity in Reinforcement Learning:
1. Stochastic policy — randomness in action selection.
2. Stochastic MDP — randomness in state transitions.
3. Stochastic reward — randomness in reward generation.

##### **State transition probability**

The environment determines what happens next. Is the outcome random?

**Stochastic MDP — randomness in state transitions.**

The transition model becomes :

\[ p(s_{t+1}\mid s_t,a_t) \]

The agent selects an action, and the environment responds with a new state.

##### **Reward transition probability**

The environment evaluates the outcome. Is the feedback random?


- Deterministic reward
  A deterministic reward function can be written as:
\[
r_t=R(s_t,a_t,s_{t+1})
\]
For a given state, action, and next state, the reward is fixed.

- Stochastic Rewards
But in some environments, rewards are random. We can model this using a reward distribution:
\[
\boxed{
R(r|s,a,s')
}
\]


The reward function describes the immediate feedback received by the agent.

at state s, taking action a, the probability to get reward 
\[ p(r | s, a) \]
Stochastic reward — randomness in reward generation.


**Example:**
Imagine a robot completing a delivery.

Even if it reaches the same destination using the same route:
- It might receive a reward of 100.
- It might receive a reward of 90.
- It might receive a reward of 110.
Perhaps the reward depends on a randomly generated delivery bonus.

This is stochastic reward.

**An important subtlety**:Reward randomness and transition randomness are independent concepts.

An MDP can have:
- Deterministic transitions + deterministic rewards.
- Stochastic transitions + deterministic rewards.
- Deterministic transitions + stochastic rewards.
- Stochastic transitions + stochastic rewards.
There is no requirement that they must be stochastic together.


----


##### **Policy**

The agent decides what to do. Is its decision random?

A policy tells the agent which actions to take at each state.
The agent's decision-making strategy is called a policy:
Mathematically policies can be described by conditional probabilities  \( \pi(a\mid s) \):

\[ \pi_\theta(a_t\mid s_t) \]

Here:

- \(\pi\): Policy.
- \(\theta\): Policy parameters.
- \(a_t\): Action.
- \(s_t\): Current state.


A policy can be 
- **deterministic**: 
  A deterministic policy always selects the same action for a given state.
  Output: One specific action
- **stochastic**: randomness in action selection.
  - the policy can select different actions when given the same state.
  - Outpu: 	Probability distribution over actions. For a stochastic policy, it specifies the probability distribution over possible actions given the current state.


**Why do we need a stochastic policy in the first place? Why not always choose the action with the highest probability?**

There are two important reasons.

**Reason 1: Exploration**

Suppose the actor outputs:

\[
\pi_\theta(a|s)=
\begin{cases}
0.9 & a=\text{Left}\\
0.1 & a=\text{Right}
\end{cases}
\]

If we always choose the action with the highest probability, we always choose Left.

We might never discover that Right produces a much higher long-term reward.

Sampling allows the agent to explore actions that currently have lower probabilities.

**Reason 2: Differentiable policy optimization**

Policy Gradient uses:

\[
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_{s,a\sim\pi_\theta}
\left[
\nabla_\theta\log\pi_\theta(a|s)
A^\pi(s,a)
\right]
}
\]

This equation assumes that the policy defines a probability distribution over actions.

The gradient adjusts the probability of actions:

- Positive advantage → increase action probability.
- Negative advantage → decrease action probability.

This gives us a direct way to optimize a policy using gradient descent/ascent.

**Connection to SAC and PPO**

This distinction also helps explain why different algorithms use different policy representations.

| Algorithm | Policy             |
| --------- | ------------------ |
| REINFORCE | Stochastic         |
| A2C / A3C | Stochastic         |
| PPO       | Usually stochastic |
| SAC       | Stochastic         |
| DDPG      | Deterministic      |
| TD3       | Deterministic      |

For continuous control:

- PPO and SAC commonly use Gaussian policies.
- DDPG and TD3 use deterministic actor networks, with exploration noise added during data collection.

An interesting point: a deterministic policy can still operate in a stochastic MDP. The environment can remain random even when the agent always chooses the same action for a given state.

----

**Compare the Three Types of Stochasticity**

This is the most important table to remember.

| Concept               | What is random?  | Mathematical representation | Controlled by |
| --------------------- | ---------------- | --------------------------- | ------------- |
| Stochastic policy     | Action selection | \(\pi(a\|s)\)             | Agent         |
| Stochastic transition | Next state       | \(P(s'\|s,a)\)            | Environment   |
| Stochastic reward     | Immediate reward | \(R(r\|s,a,s')\)          | Environment   |


A useful mental model for RL: A trajectory can contain three separate stochastic sampling steps:
\[
\boxed{
s_t
\xrightarrow[\text{policy}]{a_t\sim\pi}
a_t
\xrightarrow[\text{environment}]{s_{t+1}\sim P}
s_{t+1}
\xrightarrow[\text{reward model}]{r_t\sim R}
r_t
}
\]

This separation will help you understand Actor-Critic, PPO, and SAC much more clearly.



#### **Markov property**: 

In an MDP, the transition dynamics satisfy the **Markov property**: **the next state depends only on the current state and action, not the full history.**
which refers to the memoryless property of a stochastic process. 

Mathematically, it means 

\[ P(s_{t+1},a_{t+1}\mid s_t, a_t, s_{t-1}, a_{t-1}, \ldots,s_1, a_1) = P(s_{t+1},a_{t+1}\mid s_t, a_t) \]
\[ P(r_{t+1}\mid s_t, a_t, s_{t-1}, a_{t-1}, \ldots,s_1, a_1) = P(r_{t+1}\mid s_t, a_t) \]

That is, the next state or reward merely depends on the present state and action rather than the previous states or actions.

Equivalently (conditional independence):

\[ s_{t+1} independent (s_{1:t-1}, a_{1:t-1}) \mid (s_t, a_t)\]


Markov property is important for deriving the fundamental Bellman equation of MDPs as shown in the next chapter.


----

#### **MDP & Markov Chain**

Q: Can we turn a Markov decision process into a Markov chain?

state -> (state, action)

|            |  Markov Chain | MDP|
|------------|---------------|-----|
| actions    | None                           | \(a_t \sim \pi(a_t\mid s_t)\) |
| transition |  \(p(s_{t+1}\mid s_t)\)    | \(p(s_{t+1}\mid s_t,a_t)\) |

Important insight:

**An MDP can be transformed into a Markov Chain by combining the state and action into a joint state representation.**

An MDP defines **The transition probability** becomes:

\[ \begin{aligned} &P((s_{t+1},a_{t+1})\mid(s_t,a_t))\ &=P(s_{t+1}\mid s_t,a_t) \pi_\theta(a_{t+1}\mid s_{t+1}) \end{aligned} \]

This describes the probability of reaching the next state given the current state and action.

This transformation is important because it allows us to analyze RL using Markov Chain theory and linear algebra.



**Why do we  environment transition  condition on both state and action?**

Because the environment's transition depends on what the agent does.

For example, suppose a robot is currently at position \(s_t\).
- If it chooses move_left, it may reach \(s_{\text{left}}\).
- If it chooses move_right, it may reach \(s_{\text{right}}\).
Therefore:
\[
P(s_{t+1}\mid s_t)
\]

alone does not fully describe the environment's transition unless we also account for the policy that chooses actions.


There are actually two Markov properties working together:

**Property 1: Environment dynamics**
\[P(s_{t+1}\mid s_t,a_t,\text{history})=P(s_{t+1}\mid s_t,a_t)
\]

**Property 2: Markov policy**
\[\pi(a_{t+1}\mid s_{t+1},\text{history})=\pi(a_{t+1}\mid s_{t+1})\]

Together, they imply that the future trajectory distribution, given the current next state, does not depend on the earlier history.



### 2.3 Partially Observable Markov Decision Process (POMDP)

In real-world environments, the agent may not directly observe the complete underlying state.

For example:

- A robot receives camera images rather than the complete physical state.
- A self-driving car observes sensor measurements rather than the true state of every vehicle.
- An agent may not know the opponent's strategy in a game.

A POMDP introduces:

\[ \mathcal M=(\mathcal S,\mathcal A,\mathcal O,\mathcal T,\mathcal E,r) \]

| Component        | Meaning                       | Math|
| ---------------- | ----------------------------- |-----|
| \(\mathcal S\) | Hidden state space            |      |
| \(\mathcal A\) | Action space                  |      |
| \(\mathcal O\) | Observation space             |      |
| \(\mathcal T\) | State transition operator     |                         |
| \(\mathcal E\) | Observation/emission operator | a probalitiy of observation given state   |
| \(r\)          | Reward function               |      |

The agent receives observations instead of directly accessing the true state.

The lecture focuses on fully observable MDPs for now.

### 2.4 Trajectory Distribution

Trajectory : A trajectory is a state-action-reward chain.


![image](../../images/rl/policy-concept.png)


Suppose an agent interacts with an environment for \(H\) time steps.

At each time step:
1. Current environment state，the agent observes the current state \(s_t\)
2. The agent selects an action \(a_t\)： Sampled from policy \(\pi_\theta(a_t|s_t)\)
3. The environment transitions to the next state \(s_{t+1}\)： Generated by transition probability \(p(s_{t+1}|s_t,a_t)\)

A trajectory represents one complete sequence of interactions(states and actions) between the agent and environment.

\[ \tau=(s_1,a_1,s_2,a_2,\ldots,s_H,a_H) \]

We want to calculate:
\[ p_\theta(\tau) = p_\theta(s_1,a_1,s_2,a_2,\ldots,s_H,a_H)\]

In plain English:
**What is the probability that the agent and environment generate exactly this sequence of states and actions?**


The probability of generating a trajectory under policy \(\pi_\theta\) is:

\[ \boxed{ p_\theta(\tau) = p_\theta(s_1,a_1,s_2,a_2,\ldots,s_H,a_H)  = p(s_1) \prod_{t=1}^{H} \pi_\theta(a_t\mid s_t) p(s_{t+1}\mid s_t,a_t) } \]

Let's understand where this equation comes from.



Using the probability chain rule:

\[ \begin{aligned} p_\theta(\tau) =&p(s_1) p(a_1\mid s_1) p(s_2\mid s_1,a_1)\ &\cdots p(a_H\mid s_H) p(s_{H+1}\mid s_H,a_H) \end{aligned} \]

We then apply:

1. The policy generates actions: \(p(a_t\mid s_t)=\pi_\theta(a_t\mid s_t)\).
2. The environment generates the next state: \(p(s_{t+1}\mid s_t,a_t)\).
3. The Markov property lets us condition each transition only on the current state and action.

This produces the trajectory distribution.

**Why is this important?**

- The policy parameters \(\theta\) determine the trajectory distribution.
- Changing the policy changes the probability of visiting different states and taking different actions.

This is the foundation of policy optimization.

#### Derivation
**Step 1: Apply the probability chain rule**
The most important mathematical foundation here is the chain rule of probability.

For any three random variables \(A,B,C\):
\[ p(A,B,C)  =  p(A)p(B|A)p(C|A,B)\]

For four random variables:
\[p(A,B,C,D)=p(A)p(B|A)p(C|A,B)p(D|A,B,C)\]

The general rule is:
\[
\boxed{p(X_1,\ldots,X_n)=p(X_1)\prod_{i=2}^{n}p(X_i|X_1,\ldots,X_{i-1})}
\]

Notice something important:

The chain rule does not require the Markov property.

It is a general probability identity. Each variable is conditioned on all preceding variables.

Now apply it to our trajectory.

For simplicity, let's use \(H=2\):
\[
\tau=(s_1,a_1,s_2,a_2,s_3)
\]

Applying the chain rule:
\[
\begin{aligned}
p_\theta(\tau)
={}&p(s_1)\\
&\cdot p_\theta(a_1|s_1)\\
&\cdot p_\theta(s_2|s_1,a_1)\\
&\cdot p_\theta(a_2|s_1,a_1,s_2)\\
&\cdot p_\theta(s_3|s_1,a_1,s_2,a_2)
\end{aligned}
\]

This is simply the chain rule. We haven't made any RL-specific assumptions yet.

Notice that some conditional probabilities depend on the entire history.

For example:
\[
p_\theta(a_2|s_1,a_1,s_2)
\]

This represents the probability of selecting action \(a_2\), given everything that happened previously.

But in a standard Markov policy, we can simplify this.


**Step 2: Apply the policy definition**

What determines the agent's action?

**The policy!**

A stochastic policy is defined as:
\[
\boxed{\pi_\theta(a_t|s_t)=p_\theta(a_t|s_t)}
\]

It specifies the probability of selecting action \(a_t\) when the agent is in state \(s_t\).

For our example:
\[
p_\theta(a_1|s_1)=\pi_\theta(a_1|s_1)
\]

And:
\[
p_\theta(a_2|s_1,a_1,s_2)=\pi_\theta(a_2|s_2)
\]

The second equality assumes a **Markov policy: the action distribution depends only on the current state, not the entire history.**

Why can we do this?

Because the policy is designed to make decisions based on the current state:
\[
a_t\sim\pi_\theta(\cdot|s_t)
\]

Therefore, we can rewrite the previous equation:
\[
\begin{aligned}
p_\theta(\tau)
={}&p(s_1)\\
&\cdot\pi_\theta(a_1|s_1)\\
&\cdot p_\theta(s_2|s_1,a_1)\\
&\cdot\pi_\theta(a_2|s_2)\\
&\cdot p_\theta(s_3|s_1,a_1,s_2,a_2)
\end{aligned}
\]

We have simplified the action probabilities, but the transition probabilities still depend on the entire history.

Let's simplify those next.


**Step 3: Apply the Markov property**
Recall the **Markov property**:
Given the current state, the future state distribution does not depend on the previous history.

Mathematically:
\[
\boxed{p(s_{t+1}|s_1,a_1,\ldots,s_t,a_t)=p(s_{t+1}|s_t,a_t)}
\]

Why is this reasonable?

In an MDP, the current state is assumed to contain all the information needed to determine the distribution of the next state, given the selected action.

For our example:
\[
p_\theta(s_2|s_1,a_1)=p(s_2|s_1,a_1)
\]

And:
\[
\begin{aligned}
&p_\theta(s_3|s_1,a_1,s_2,a_2)\\
&=p(s_3|s_2,a_2)
\end{aligned}
\]

Notice that the environment transition probability is **written as \(p\), rather than \(p_\theta\)**.

Why?

Because the environment's transition dynamics are assumed to be **independent of the policy parameters \(\theta\)**.

The agent chooses actions through its policy, but the environment determines the next state according to its own transition dynamics.

Now our equation becomes:
\[
\begin{aligned}
p_\theta(\tau)
={}&p(s_1)\\
&\cdot\pi_\theta(a_1|s_1)\\
&\cdot p(s_2|s_1,a_1)\\
&\cdot\pi_\theta(a_2|s_2)\\
&\cdot p(s_3|s_2,a_2)
\end{aligned}
\]

We have reached the desired structure!

**Step 4: Generalize to H time steps**
Let's look at the pattern.

For \(H=2\):
\[
\begin{aligned}
p_\theta(\tau)
={}&p(s_1)\\
&\cdot\pi_\theta(a_1|s_1)p(s_2|s_1,a_1)\\
&\cdot\pi_\theta(a_2|s_2)p(s_3|s_2,a_2)
\end{aligned}
\]

For \(H=3\):
\[
\begin{aligned}
p_\theta(\tau)
={}&p(s_1)\\
&\cdot\pi_\theta(a_1|s_1)p(s_2|s_1,a_1)\\
&\cdot\pi_\theta(a_2|s_2)p(s_3|s_2,a_2)\\
&\cdot\pi_\theta(a_3|s_3)p(s_4|s_3,a_3)
\end{aligned}
\]

We can identify the repeated pattern:
\[
\pi_\theta(a_t|s_t)p(s_{t+1}|s_t,a_t)
\]

There is one such pair for every time step.

Therefore, using product notation:
\[
\boxed{p_\theta(\tau)=p(s_1)\prod_{t=1}^{H}\pi_\theta(a_t|s_t)p(s_{t+1}|s_t,a_t)}
\]

This is the trajectory probability distribution.

**Understand the equation component by component**

Let's break down the final equation:
\[
p_\theta(\tau)= \
\underbrace{p(s_1)}_{\text{Initial state}}
\prod_{t=1}^{H}
\underbrace{\pi_\theta(a_t|s_t)}_{\text{Agent's policy}}
\underbrace{p(s_{t+1}|s_t,a_t)}_{\text{Environment dynamics}}
\]

| Component	| Meaning	| Depends on \(\theta\)?|
|-----------|---------|-----------------------|
|\(p(s_1)\)	|Initial state distribution	Usually | no |
|\(\pi_\theta(a_t \mid s_t)\)	|Probability of selecting action	| Yes |
|\(p(s_{t+1} \mid s_t,a_t)\)	|Probability of next state	| No |

This table reveals something fundamental.

**The policy parameters \(\theta\) influence the trajectory probability through the action-selection probabilities.**

But there is an indirect effect worth understanding:

Changing the policy changes which actions are selected, which changes which states the agent visits, which in turn changes future action-selection probabilities.

This is why optimizing a policy can change the entire trajectory distribution, not just the probability of an individual action.

**Important notation clarification: \(s_H\) versus \(s_{H+1}\)**

There is a small inconsistency in your original notation.

You wrote:
\[
\tau=(s_1,a_1,\ldots,s_H,a_H)
\]

But your probability equation includes:
\[
p(s_{H+1}|s_H,a_H)
\]

If we execute \(H\) actions, the environment produces \(H+1\) states.

Therefore, the mathematically consistent definition is:
\[
\boxed{ \
\tau=(s_1,a_1,s_2,a_2,\ldots,s_H,a_H,s_{H+1})
}
\]

And:
\[
\boxed{ p_\theta(\tau) =\
p(s_1) \
\prod_{t=1}^{H}
\pi_\theta(a_t|s_t)
p(s_{t+1}|s_t,a_t)
}
\]

Alternatively, if we define a trajectory that ends immediately after action \(a_H\), without including the resulting state \(s_{H+1}\), its probability is:
\[
p_\theta(s_1,a_1,\ldots,s_H,a_H) \
= \
p(s_1)
\prod_{t=1}^{H-1}
\pi_\theta(a_t|s_t)
p(s_{t+1}|s_t,a_t)
\cdot
\pi_\theta(a_H|s_H)
\]

Both conventions are valid. Just be consistent about whether the terminal state is included.


**Why this derivation is important for Policy Gradients**

Now we can see why the lecture derives this equation before introducing the log-derivative trick.

Starting from:
\[
p_\theta(\tau) \
= \
p(s_1)
\prod_{t=1}^{H}
\pi_\theta(a_t|s_t)
p(s_{t+1}|s_t,a_t)
\]

Take the logarithm:
\[
\begin{aligned}
\log p_\theta(\tau)
={}&\log p(s_1)\\
&+\sum_{t=1}^{H}\log\pi_\theta(a_t|s_t)\\
&+\sum_{t=1}^{H}\log p(s_{t+1}|s_t,a_t)
\end{aligned}
\]

Differentiate with respect to \(\theta\):
\[
\begin{aligned}
\nabla_\theta\log p_\theta(\tau)
={}&\underbrace{\nabla_\theta\log p(s_1)}_{0}\\
&+\sum_{t=1}^{H}
\nabla_\theta\log\pi_\theta(a_t|s_t)\\
&+\underbrace{\sum_{t=1}^{H}
\nabla_\theta\log p(s_{t+1}|s_t,a_t)}_{0}
\end{aligned}
\]

The initial-state distribution and environment dynamics do not depend on \(\theta\).

Therefore:
\[
\boxed{ \
\nabla_\theta\log p_\theta(\tau) \
= \
\sum_{t=1}^{H}
\nabla_\theta\log\pi_\theta(a_t|s_t)
}
\]

This is the crucial result that makes Policy Gradient practical.

We do not need to differentiate through the environment!

**We only need to differentiate through the policy network.**

This is particularly powerful in model-free RL, where the environment dynamics may be unknown, non-differentiable, or implemented in an external simulator.




My recommendation: Remember the derivation as three layers:
1. Probability chain rule: Decompose the joint probability into conditional probabilities.
2. Policy definition + Markov property: Simplify the conditional probabilities into policy probabilities and environment transition probabilities.
3. Product notation: Express the repeated agent–environment interaction compactly.
Once these three layers are clear, the subsequent derivation of REINFORCE becomes much more natural.



### 2.5 State and State-Action Marginals

Instead of analyzing the probability of an entire trajectory, sometimes we only need the probability of visiting a particular state or state-action pair.

These are called marginal distributions.

#### State marginal:

\[ p_\theta(s_t) = \sum_{a_{1:H},s_{1:t-1}, s_{t+1:H}} p(s_1)\prod_{t'=1}^{t-1}\pi_\theta(a_{t'}|s_{t'})p(s_{t'+1} | s_{t'}, a_{t'}) \]
\[  = \sum_{a_{1:t-1},s_{1:t-1}} p(s_1)\prod_{t'=1}^{t-1}\pi_\theta(a_{t'}|s_{t'})p(s_{t'+1} | s_{t'}, a_{t'}) \]

The state distribution at time \(t\) is determined by all previous states and actions.



Q: Waht if we just want to samples from the state marginal?

run the policy(from simulator or real world) to get the whole trajectory, take the state at time step t, that is a sample from the state marginal.



#### State-action marginal:

\[ p_\theta(s_t,a_t) \]

For a policy:

\[ \boxed{ p_\theta(s_t,a_t) = p_\theta(s_t)\pi_\theta(a_t\mid s_t) } \]

Why do we care?

Because we often want to calculate the expected reward over states and actions rather than enumerate every possible trajectory.

This simplifies the mathematical representation of the RL objective.

## Part 2 - Defining the RL Objective

### 3.1 Why optimize long-term reward?

#### **Reward function**

reward function,\(r(s_t, a_t) \) 
- tell us which states and actions are better
- is associated for each state action pair \((s, a) \).
- represent the immediate reward at time \(t\).



Consider an autonomous vehicle.

A decision that produces a high immediate reward might be dangerous in the future.

For example:

- Accelerating aggressively may save a few seconds.
- But it may increase the probability of an accident.
- Avoiding an obstacle early may prevent a much larger future penalty.

Therefore, RL does not simply optimize immediate rewards.

It optimizes long-term expected reward.

Let:

\[ r(s_t,a_t) \]

represent the immediate reward at time \(t\).

The total reward of a trajectory is:

\[ R(\tau)=\sum_{t=1}^{H}r(s_t,a_t) \]

The objective is:

\[ \boxed{ \theta^* = \arg\max_\theta \mathbb E_{\tau\sim p_\theta(\tau)} \left[ \sum_{t=1}^{H}r(s_t,a_t) \right] } \]

Interpretation:

- \(\theta\): Parameters of the policy.
- \(\tau\): A sampled trajectory.
- \(R(\tau)\): Total trajectory reward.
- \(\mathbb E\): Expected reward over possible trajectories.
- \(p_\theta(\tau)\): Probability of generating that trajectory. \[ \boxed{ p_\theta(\tau) = p_\theta(s_1,a_1,s_2,a_2,\ldots,s_H,a_H)  = p(s_1) \prod_{t=1}^{H} \pi_\theta(a_t\mid s_t) p(s_{t+1}\mid s_t,a_t) } \]
The goal is to find policy parameters that maximize expected total reward.

#### Reward transition 
is the process of getting a reward after taking an action. 
- deterministic 
- stochastic:  use conditional probabilities \(p(r|s,a) \) to describe general reward transition. 

we should always use \(p(r|s,a) \) instead of \(p(r|s,s') \) because we want to punish or encourage an action instead of the next state.


#### **Return (total rewards/cumulative rewards)**

The return of this trajectory is the sum of all the rewards collected along the trajectory

Return can be used to evaluate the goodness of policies.


### 3.2 The Markov Chain View 

Using the linearity of expectation:

\[ \begin{aligned} J(\theta) &= \mathbb E_{\tau\sim p_\theta(\tau)} \left[\sum_{t=1}^{H}r(s_t,a_t)\right]\ &= \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta} [r(s_t,a_t)] \end{aligned} \]

For discrete state and action spaces:

\[ J(\theta) = \sum_{t=1}^{H} \sum_{s_t,a_t} p_\theta(s_t,a_t)r(s_t,a_t) \] 


since: 
\( p_\theta(s_t, a_t) = \pi_{\theta}(a_t|s_t)p(s_t)= \pi_{\theta}(a_t|s_t) \sum_{a_{1:t-1},s_{1:t-1}} p(s_1)\prod_{t'=1}^{t-1}\pi_\theta(a_{t'}|s_{t'})p(s_{t'+1}  | s_{t'}, a_{t'}) \)


This can also be expressed using vectors.

Let:

- \(\mu_t\): State-action probability vector.
we should define \(\boldsymbol{\mu}_t\) as the distribution at one particular time step.
It represents the probability distribution over all possible state-action pairs at time \(t\).



\[
\boldsymbol{\mu_t}=
\begin{bmatrix}
p(s_1=1,a_1=1) \\
p(s_1=1,a_1=2) \\
\vdots \\
p(s_2=1,a_2=1) \\
p(s_2=1,a_2=2) \\
\vdots \\
\end{bmatrix}
\]

\[
\boldsymbol{\mu}_t\in
\mathbb R^{|\mathcal S||\mathcal A|}
\]




- \( T_{\theta,i,j}\): the transition matrix 

\[ T_{\theta,i,j}=P(s'=s_i\mid s_t=s_j, a=a_j)\pi_{\theta }(a'=a_i| s'= s_i) \]

Let:
- \(j\): Index of the current state-action pair \((s,a)\).
- \(i\): Index of the next state-action pair \((s',a')\).


Then:
\[
\boxed{
T_{\theta,(s',a'),(s,a)} = P(s'\mid s,a)\pi_\theta(a'\mid s')
}
\]

- This is the probability of transitioning from the current state-action pair \((s,a)\) to the next state-action pair \((s',a')\).


Notice that this transition consists of two stochastic processes:
1. The environment selects the next state according to \(P(s'\mid s,a)\).
2. The policy selects the next action according to \(\pi_\theta(a'\mid s')\).


#### State-action transition mechanism
- Current state-action ： \((s_t,a_t)\)

- Environment: \(P(s_{t+1}\mid s_t,a_t)\)

- Next state \(s_{t+1}\)

- Policy: \(\pi_\theta(a_{t+1}\mid s_{t+1})\)

- Next state-action \((s_{t+1},a_{t+1})\)


Using the law of total probability, sum over all possible previous state-action pairs:
\[
\begin{aligned}
&p_\theta(s_{t+1},a_{t+1})\
&=
\sum_{s_t,a_t}
p_\theta(s_{t+1},a_{t+1},s_t,a_t)
\end{aligned}
\]

Using the conditional probability chain rule:

\[
\begin{aligned}
&p_\theta(s_{t+1},a_{t+1})\
&=
\sum_{s_t,a_t}
p_\theta(s_t,a_t)
P(s_{t+1}\mid s_t,a_t)
\pi_\theta(a_{t+1}\mid s_{t+1})
\end{aligned}
\]

Now compare this with the definition of \(T_\theta\):
\[
\begin{aligned}
&p_\theta(s_{t+1},a_{t+1})\
&=
\sum_{s_t,a_t}
T_\theta((s_{t+1},a_{t+1}),(s_t,a_t))
p_\theta(s_t,a_t)
\end{aligned}
\]

then we can represent the evolution of an RL state-action distribution as a linear dynamical system.



\[ \boxed{ \mu_{t+1} = T_{\theta} \mu_t } \]

- Because every element of the next probability distribution is the weighted sum of probabilities from all possible previous state-action pairs.

- This transition matrix describes how the state-action distribution evolves under policy \(\pi_\theta\).



then： 
\[ \boxed{ \mu_{t} = T_{\theta}^{t-1} \mu_1 } \]


##### Property 1: \(T_\theta\) is column-stochastic.

For every current state-action pair:
\[
\sum_{s',a'}
T_\theta((s',a'),(s,a))=1
\]

Why?
\[
\begin{aligned}
&\sum_{s',a'}
P(s'\mid s,a)\pi_\theta(a'\mid s')\
&=
\sum_{s'}P(s'\mid s,a)
\underbrace{\sum_{a'}\pi_\theta(a'\mid s')}_{=1}\
&=1
\end{aligned}
\]

Consequently, if \(\boldsymbol{\mu}_t\) is a valid probability distribution, so is \(\boldsymbol{\mu}_{t+1}\).

##### Property 2: The transition matrix depends on the policy parameters.
\[
T_\theta=T(\pi_\theta,P)
\]

Even if the environment dynamics \(P\) remain unchanged, updating the policy changes \(T_\theta\).

This is particularly important for understanding policy optimization: changing the policy changes the state-action distribution.

#### Expressing the objective using state-action marginals

- \(\vec r\): Reward vector.

\[
\boldsymbol{\vec r}
=
\begin{bmatrix}
r(s_1=1,a_1=1) \\
r(s_1=1,a_1=2) \\
\vdots \\
r(s_2=1,a_2=1) \\
r(s_2=1,a_2=2) \\
\vdots \\
\end{bmatrix}
\]




\[ \begin{aligned} 
J(\theta) &= \mathbb E_{\tau\sim p_\theta(\tau)} \left[\sum_{t=1}^{H}r(s_t,a_t)\right]\\
&= \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta} [r(s_t,a_t)]\\
&= \sum_{t=1}^{H} \sum_{s_t,a_t} p_\theta(s_t,a_t)r(s_t,a_t)\\
&= \sum_{t=1}^{H} \sum_i \mu_{t,i} r_i \\
&= \sum_{t=1}^{H}\mu_t^T\vec r \\
&= [\sum_{t=1}^{H}T_{\theta}^{t-1} \mu_1 ]^T \vec r \\
\end{aligned} \]


This is one of the key mathematical insights in this lecture:

The RL objective can be represented as the inner product between the state-action distribution and the reward vector.

The policy parameters influence the expected reward not only through the actions selected, but also through the state-action distribution generated by those actions over time.

This is the mathematical foundation behind the policy gradient theorem.


### 3.3 Finite horizon vs. infinite horizon

There are two common settings.

| Setting          | Objective                                          |
| ---------------- | -------------------------------------------------- |
| Finite horizon   | Maximize total reward over a fixed number of steps |
| Infinite horizon | Maximize long-run reward                           |

For a finite horizon:

\[ J(\theta)= \sum_{t=1}^{H} \mathbb E[r(s_t,a_t)] \]

For the infinite-horizon average-reward formulation used in the lecture:

\[ J(\theta)= \lim_{H\to \infty } \frac{1}{H} \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta (s_t,a_t)} [r(s_t,a_t)] \]


#### Q: Does \(p_\theta(s_t,a_t)\)  converge to stationary distribution ?
(This stable probability distribution is called a stationary distribution.)


No. This is an important distinction.

A finite Markov Chain has a unique stationary distribution if it is irreducible and aperiodic.

Under these conditions:
\[\boxed{\lim_{t\to\infty} p_\theta(s_t,a_t) = \bar{\mu}_\theta(s,a) } \]

More precisely, the Markov Chain here is the state-action chain induced by a fixed policy and environment.

The two important conditions are:
|Condition	   | Meaning|
|--------------|--------| 
|Irreducible 	 | Every state-action pair can eventually reach every other state-action pair|
|Aperiodic	   | The chain does not get trapped in a fixed periodic transition pattern |

If these conditions are not satisfied, convergence may fail or the stationary distribution may not be unique.



the long-run behavior of a Markov process will convege to  stationary distribution 


#### Stationary = the same before and after transition
The distribution evolves according to:
\[
\boldsymbol{\mu}_{t+1}=T\boldsymbol{\mu}_t
\]
A stationary distribution is a probability vector that remains unchanged after applying the transition matrix.
In other words:
\[
\boldsymbol{\mu}_{t+1}=\boldsymbol{\mu}_t
=\bar{\boldsymbol{\mu}}
\]

If the distribution converges to a stationary distribution, we have:


\[ \boxed{ \bar\mu_\theta=\mathcal T_\theta\bar\mu_\theta } \]

The stationary distribution now describes:

The long-run probability of visiting each state-action pair when continuously following policy \(\pi_\theta\).

For example:
State-action pair	Stationary probability
(Kitchen, Walk)	0.20
(Kitchen, Stay)	0.10
(Bedroom, Walk)	0.30
(Bedroom, Stay)	0.40
Total	1.00

These probabilities describe the long-run behavior of the agent.


#### Important mathematical connection
Rearranging:

\[ (\mathcal T_\theta-I)\bar\mu_\theta=0 \]

This means that the stationary distribution is an eigenvector of the transition operator with eigenvalue 1.

It must also satisfy the probability constraints:
\[
\bar{\mu}_i\geq 0
\]

\[
\sum_i\bar{\mu}_i=1
\]

Important: Stationary means the probability distribution does not change after a transition. It does NOT mean that the individual states stop changing.





The stationary distribution is closely connected to eigenvectors and eigenvalues in linear algebra.

The instructor emphasizes that RL algorithms usually do not directly solve for this stationary distribution. However, understanding this formulation helps us analyze RL objectives theoretically.

Note: The lecture uses an average-reward infinite-horizon formulation here. It does not develop the discounted-return formulation in this section.

### 3.4 Connecting stationary distribution to average reward
Your original objective is:
\[ J(\theta) = \lim_{H\to\infty} \frac{1}{H} \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta} [r(s_t,a_t)] \]

If the state-action distribution converges to a stationary distribution, then:
\[
p_\theta(s_t,a_t)
\longrightarrow
\bar{\mu}_\theta(s,a)
\]

Consequently:
\[ \boxed{ J(\theta) = \mathbb E_{(s,a)\sim\bar{\mu}_\theta} [r(s,a)] } \]

For discrete state-action spaces:
\[ \boxed{ J(\theta) =  \sum_{s,a} \bar{\mu}_\theta(s,a)r(s,a) } \]

This is the key connection.

Instead of calculating the reward at every time step over an infinite horizon, we can calculate the expected reward using the stationary state-action distribution.


##### Summary: Three concepts you should distinguish
|Concept	| Mathematical expression	 | Meaning|
|---------|--------------------------| -------|
|Distribution at time \(t\)	| \(\boldsymbol{\mu}_t\) |	Probability distribution at a particular time |
|Stationary distribution |	\(\bar{\boldsymbol{\mu}}=T\bar{\boldsymbol{\mu}}\)	| Distribution unchanged by transition |
|Average distribution	 | \(\frac{1}{H}\sum_{t=1}^{H}\boldsymbol{\mu}_t\)	|Average probability distribution over time| 

The relationship is:
\[
\boldsymbol{\mu}_1
\rightarrow
\boldsymbol{\mu}_2
\rightarrow
\cdots
\rightarrow
\bar{\boldsymbol{\mu}}
\]

when the chain converges.

More generally, the time-averaged distribution can converge to the stationary distribution under the usual finite, irreducible Markov Chain assumptions, even if the instantaneous distributions oscillate.


In RL, the policy determines the transition matrix \(T_\theta\), which determines the stationary distribution \(\bar{\mu}_\theta\), which in turn determines the average reward.
\[
\boxed{
\pi_\theta
\rightarrow T_\theta
\rightarrow \bar{\mu}_\theta
\rightarrow J(\theta)
}
\]

This chain of relationships is fundamental to understanding why changing a policy changes not only which actions an agent takes, but also which states it visits in the long run.


### 3.5 Expectations and stochastic systems

Why expectations matter?

In stochastic environments, a particular trajectory may produce different rewards each time.

Therefore, evaluating a policy using only one trajectory is unreliable.

We generally care about:

\[ \mathbb E[R(\tau)] \]


- For a finite horizon:

\[ \theta^*= \argmax_{\theta} J(\theta) \ 
= \argmax_{\theta} \sum_{t=1}^{H} \mathbb E[r(s_t,a_t)] \
= \argmax_{\theta} \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta (s_t,a_t)} [r(s_t,a_t)]

\]

- For the infinite-horizon average-reward formulation used in the lecture:

\[ \theta^*= \argmax_{\theta} J(\theta) \
= \argmax_{\theta}  \lim_{H\to \infty } \frac{1}{H} \sum_{t=1}^{H} \mathbb E_{(s_t,a_t)\sim p_\theta (s_t,a_t)} [r(s_t,a_t)] \
= \argmax_{\theta}   \mathbb E_{(s_t,a_t)\sim p_\theta (s_t,a_t)} [r(s_t,a_t)] 
\]



An interesting observation from the lecture:
- \(r(x)\): not smooth
- \(\pi_\theta(a=fall) = \theta\)
- \(\mathbb E_{\pi_\theta} [r(x)]\) : smooth in $\theta$

Even when the reward function itself is not smooth, its expectation under a parameterized stochastic policy can be smooth in the policy parameters.

For example:

\[ \pi_\theta(a=\text{fall})=\theta \]

Suppose falling produces reward \(-1\), while not falling produces reward \(+1\).

Then:

\[ \mathbb E[r]= \theta(-1)+(1-\theta)(+1) \]

\[ \boxed{\mathbb E[r]=1-2\theta} \]

The individual outcomes are discrete, but the expected reward changes smoothly with \(\theta\). (differentiating with respect to probabilities instead of states)
This is an important motivation for policy-gradient methods.





## Part 3 - Anatomy of an RL Algorithm

Almost all RL algorithms can be understood using three fundamental components.

### 4.1 The three components

| Component                     | Function                             | Typical implementation                            |
| ----------------------------- | ------------------------------------ | ------------------------------------------------- |
| Generate samples              | Execute the current policy           | Environment interaction                           |
| Fit a model / estimate return | Understand the quality of experience | Dynamics model, value function, reward estimation |
| Improve policy                | Update the agent's strategy          | Policy optimization                               |

The learning loop is:

\[ \boxed{ \text{Sampling} \rightarrow \text{Evaluation} \rightarrow \text{Policy Improvement} \rightarrow \text{Sampling} } \]

### 4.2 Two implementation examples

Example A: 

- Generate experience using the current policy.
- Estimate the return. 
- Use gradient of exepected reward to improve the policy.

Example B: RL by backpropagation (Model-based RL)

- Generate samples by running a parameterized policy.
- Fit a model of the environment with network
- Backpropagate gradients through the policy and update its parameters.

The difference is primarily how the algorithm estimates outcomes and improves the policy.

### 4.3 Computational cost

The lecture identifies an important practical consideration: different parts of RL have very different computational costs.

| Component                            | Relative cost           |
| ------------------------------------ | ----------------------- |
| Fit model / estimate return          | Often relatively fast   |
| Generate samples on real hardware    | Expensive               |
| Generate samples in a fast simulator | Potentially much faster |
| Improve policy                       | Often relatively fast   |

For example, real-world robot interaction may take one second of real time for every second of experience.

A fast simulator might generate experience thousands of times faster than real time.

This explains why sample efficiency is such an important consideration in RL.

Engineering insight: An algorithm that requires fewer environment interactions can be much more practical when interacting with real robots, vehicles, or industrial systems.

## Part 4 - Value Functions and Q-functions

One of the central challenges in RL is estimating the expected long-term reward.

### 1. Start with the RL objective


\[ J(\theta) = \mathbb E_{\tau\sim p_\theta(\tau)} \left[ \sum_{t=1}^{H}r(s_t,a_t) \right] \]

Here:

- \(\tau\): a complete trajectory.
- \(p_\theta(\tau)\): the probability distribution over trajectories induced by policy \(\pi_\theta\).
- \(r(s_t,a_t)\): the reward at time step \(t\).
- \(H\): the episode horizon.

In plain English:

> Generate trajectories using policy \(\pi_\theta\), calculate the total reward of each trajectory, and take the expected value.

For example, imagine a robot navigating a maze:

| Time | State     | Action     | Reward |
| ---- | --------- | ---------- | ------ |
| 1    | Start     | Move right | 0      |
| 2    | Corridor  | Move right | 0      |
| 3    | Near goal | Move up    | 0      |
| 4    | Goal      | Finish     | +10    |

The trajectory return is:

\[ G = 0+0+0+10=10 \]

The objective \(J(\theta)\) is the expected trajectory return over all possible trajectories generated by the policy.

**The problem:** Evaluating the complete trajectory requires considering all future states, actions, and rewards.

Can we decompose this calculation?

Yes. We use the law of iterated expectations.


**The key idea behind this derivation is:**

The key idea is to learn functions that tell us how good a state or action is.

Instead of evaluating an entire trajectory from beginning to end, we define a function&#x20;\(Q(s,a)\)&#x20;that tells us the expected total future reward if we take action&#x20;\(a\)&#x20;in state&#x20;\(s\), and then follow the current policy.

This is the central idea behind the **Q-function. Let's derive it step by step.


### 2. Expand the expectation step by step

Let's focus on the first time step.

The trajectory begins with:

1. Sample the initial state \(s_1\).
2. Sample an action \(a_1\) according to the policy.
3. Receive reward \(r(s_1,a_1)\).
4. Transition to the next state \(s_2\).
5. Sample the next action \(a_2\).
6. Continue until the episode ends.

We can express the expected return as nested expectations:

\[ \begin{aligned} J(\theta) =&\ \mathbb E_{s_1\sim p(s_1)} \Big[ \mathbb E_{a_1\sim\pi_\theta(a_1\mid s_1)} \Big[ r(s_1,a_1)\ &+ \mathbb E_{s_2\sim p(s_2\mid s_1,a_1)} \Big[ \mathbb E_{a_2\sim\pi_\theta(a_2\mid s_2)} [ r(s_2,a_2)+\cdots ] \Big] \Big] \Big] \end{aligned} \]

Let's understand why each expectation appears:

| Expression                                         | Meaning                                     |
| -------------------------------------------------- | ------------------------------------------- |
| \(\mathbb E_{s_1\sim p(s_1)}\)                  | Average over possible initial states        |
| \(\mathbb E_{a_1\sim\pi_\theta(a_1\mid s_1)}\) | Average over actions selected by the policy |
| \(r(s_1,a_1)\)                                   | Immediate reward                            |
| \(\mathbb E_{s_2\sim p(s_2\mid s_1,a_1)}\)      | Average over possible next states           |
| \(\mathbb E_{a_2\sim\pi_\theta(a_2\mid s_2)}\) | Average over the next actions               |
| \(r(s_2,a_2)+\cdots\)                            | Remaining future rewards                    |

Notice that the reward at the first step is separated from all subsequent rewards.

This is the important observation.

### 3. The key step: Define the Q-function

Look at the expression inside the expectation over \(a_1\):

\[ \begin{aligned} r(s_1,a_1)\ + \mathbb E_{s_2\sim p(s_2\mid s_1,a_1)} \left[ \mathbb E_{a_2\sim\pi_\theta(a_2\mid s_2)} [r(s_2,a_2)+\cdots] \right] \end{aligned} \]

This expression represents:

- The immediate reward from taking \(a_1\) in \(s_1\).
- Plus the expected future rewards after taking that action.

**What if we define a function to represent this entire expression?**

That function is the Q-function:

\[ \boxed{ Q_\pi(s_1,a_1) = \mathbb E_\pi \left[ \sum_{t=1}^{H}r(s_t,a_t) \mid s_1,a_1 \right] } \]

More explicitly:

\[ \boxed{ Q_\pi(s_1,a_1) = r(s_1,a_1) + \mathbb E_{s_2\sim p(s_2\mid s_1,a_1)} \left[ \mathbb E_{a_2\sim\pi(\cdot\mid s_2)} [ r(s_2,a_2)+\cdots ] \right] } \]

The exact interpretation is:

> \(Q_\pi(s,a)\) is the expected total return obtained by taking action \(a\) in state \(s\) now, and following policy \(\pi\) afterward.

This is the fundamental definition of the Q-function.



---
**Visual intuition: What does Q(s, a) represent?**

**Current state&#x20;**\(s_1\): The agent observes its environment
\(\to\) 
Choose action \(a_1\)
**Immediate reward** \(r(s_1,a_1)\)
\(\to\) 
Environment transitions to \(s_2\)

**Future rewards under policy&#x20;**\(\pi\)

\[ r(s_2,a_2)+r(s_3,a_3)+\cdots \]

\(\to\) 
**Q-value**:  \(Q_\pi(s_1,a_1)\)  Expected immediate reward + expected future rewards

----


**Q-function Definition**

The Q-function measures the expected total future reward when taking action \(a_t\) in state \(s_t\), and subsequently following policy \(\pi\).

\[ \boxed{ Q_\pi(s_t,a_t) = \mathbb E_{\pi} \left[ \sum_{t'=t}^{H}r(s_{t'},a_{t'}) \mid s_t,a_t \right] } \]

In plain language:

Q-function answers: If I am currently in state \(s\) and take action \(a\), how much reward can I expect to receive in the future?

For example:

| State           | Action      | Q-value |
| --------------- | ----------- | ------- |
| At intersection | Turn left   | 10      |
| At intersection | Turn right  | 5       |
| At intersection | Go straight | -3      |

A higher Q-value indicates a better expected outcome under the assumed policy.




### 4. Substitute Q into the original objective

Once we have defined \(Q_\pi(s_1,a_1)\), we can replace the entire nested future-reward expression with this single function.

The original objective becomes:

\[ \boxed{ J(\theta) = \mathbb E_{s_1\sim p(s_1)} \left[ \mathbb E_{a_1\sim\pi_\theta(a_1\mid s_1)} [ Q_{\pi_\theta}(s_1,a_1) \mid s_1 ] \right] } \]


Let's compare the two expressions:

| Original formulation                                 | Q-function formulation                            |
| ---------------------------------------------------- | ------------------------------------------------- |
| Expected sum of rewards across the entire trajectory | Expected Q-value of the initial state-action pair |
| Explicitly expands future states and actions         | Compresses future rewards into \(Q_\pi(s,a)\)   |
| Requires reasoning about the complete trajectory     | Focuses on the current state and action           |

**Important:** We have not changed the objective. We have only rewritten it using a conditional expectation.

The Q-function is a mathematical representation of the expected future return, not a different reward function.

### 5. Why does this make policy optimization easier?

This is the motivation behind the last sentence in the image:

> Easy to modify \(\pi_\theta(a_1\mid s_1)\) if \(Q(s_1,a_1)\) is known!

Suppose the agent is in state \(s\), and it has three possible actions.

| Action     | Q-value | Interpretation                    |
| ---------- | ------- | --------------------------------- |
| Move left  | 2       | Expected return is relatively low |
| Move right | 10      | Expected return is highest        |
| Move up    | 5       | Expected return is moderate       |

If we know these Q-values, we have useful information for improving the policy.

For a deterministic policy, a greedy improvement would be:

\[ \boxed{ \pi_{\text{new}}(s)=\arg\max_a Q_\pi(s,a) } \]

In this example:

\[ \pi_{\text{new}}(s)=\text{Move right} \]

For a stochastic policy, we can increase the probability of selecting actions with higher Q-values.

For example, a softmax policy could be:

\[ \pi(a\mid s) = \frac{\exp(Q(s,a)/\tau)} {\sum_{a'}\exp(Q(s,a')/\tau)} \]

where \(\tau\) is a temperature parameter:

- Low temperature: more probability concentrated on high-Q actions.
- High temperature: more exploration across actions.

This illustrates why Q-values are useful: they tell the policy which actions are expected to produce better outcomes.

One important qualification: the greedy policy improvement above assumes we are improving a policy using its Q-function. In practical algorithms, Q-values are estimated and may be inaccurate, and exploration and approximation errors matter.






### 6. Connection to the Bellman equation




Let's derive it from the definition of the Q-function, rather than just presenting the formula.

#### 1. Start with the definition of Q-function

##### **Q-function Definition**
For a policy \(\pi\), define:

\[ Q_\pi(s_t,a_t) = \mathbb E_\pi \left[ \sum_{k=t}^{\infty} \gamma^{k-t}r(s_k,a_k) \mid s_t,a_t \right] \]

Where:

- \(s_t\): current state.
- \(a_t\): current action.
- \(\gamma\in[0,1]\): discount factor.
- \(r(s_k,a_k)\): reward at time step \(k\).
- \(\pi\): policy followed after the current action.

In plain English:

> \(Q_\pi(s_t,a_t)\) is the expected discounted sum of rewards, starting from state \(s_t\), taking action \(a_t\), and following policy \(\pi\) afterward.

Let's expand the summation:

\[ \begin{aligned} Q_\pi(s_t,a_t) = \mathbb E_\pi[ &r(s_t,a_t)\ &+\gamma r(s_{t+1},a_{t+1})\ &+\gamma^2r(s_{t+2},a_{t+2})\ &+\cdots \mid s_t,a_t] \end{aligned} \]

####  2. The key mathematical operation: Separate the immediate reward

Notice that we can factor out the first reward:

\[ \begin{aligned} Q_\pi(s_t,a_t) = \mathbb E_\pi[ &r(s_t,a_t)\ &+\gamma( r(s_{t+1},a_{t+1})\ &\qquad+\gamma r(s_{t+2},a_{t+2})+\cdots) \mid s_t,a_t] \end{aligned} \]

The expression inside the parentheses is exactly the future return starting at time \(t+1\).

Let's give it a name:

\[ G_{t+1} = r(s_{t+1},a_{t+1}) +\gamma r(s_{t+2},a_{t+2}) +\cdots \]

Therefore:

\[ Q_\pi(s_t,a_t) = \mathbb E_\pi[ r(s_t,a_t)+\gamma G_{t+1} \mid s_t,a_t] \]

because expectation is a linear operator,  we can take it outside the expectation:

\[ \boxed{ Q_\pi(s_t,a_t) = r(s_t,a_t) + \gamma\mathbb E_\pi[G_{t+1}\mid s_t,a_t] } \]

- If the reward is deterministic given \(s_t,a_t\),
- if  the reward is stochastic use the expected immediate reward \(r(s,a)\)
  
This is the first important result.

####  3. Connect future return to the Value function

Now we need to understand what \(G_{t+1}\) represents.

At time \(t+1\):

1. The environment transitions to a new state \(s_{t+1}\).
2. The agent observes that state.
3. The policy selects an action \(a_{t+1}\).
4. The agent continues collecting rewards.

Recall the definition of the state-value function:

##### **Value function Definition**

The value function measures the expected total future reward starting from a state and following policy \(\pi\).

\[ \boxed{ V_\pi(s_t) = \mathbb E_{\pi} \left[ \sum_{t'=t}^{H}r(s_{t'},a_{t'}) \mid s_t \right] } \]



The value of a state is the expected Q-value of actions selected by the current policy.



\[ V_\pi(s) = \mathbb E_\pi \left[ \sum_{k=0}^{\infty}\gamma^k r(s_{t+k},a_{t+k}) \mid s_t=s \right] \]

**State-value function:**

\[ V_\pi(s_{t}) = \mathbb E_\pi[G_{t}\mid s_{t}] \]

This means: **The value function&#x20;**\(V_\pi(s_{t})\)**&#x20;is the expected future return when we arrive at state&#x20;**\(s_{t}\)**&#x20;and subsequently follow policy&#x20;**\(\pi\)**.**


##### Value fucnction V(s) & Q-function Q(s,a) 

- The fundamental mathematical difference between the state-value function \(V^\pi\) and the action-value function \(Q^\pi\) is **what we condition on** when calculating the expected return.

- \(V^\pi\) evaluates **a state**, while \(Q^\pi\) evaluate**s a particular action taken in that state**.


###### *Why is V(s) the expectation of Q(s,a)?**

There is another relationship we need to derive.

Recall:

\[ V_\pi(s) = \mathbb E_\pi[G_t\mid s_t=s] \]

When the agent is in state \(s\), it selects an action according to policy \(\pi(a\mid s)\).

Law of Total Probability (marginalization + chain rule):

\[p(y) = \sum_x p(x,y) = \sum_x p(x)p(y|x)=\mathbb E_{x\sim p(x)} [p(y\mid x)]\]

We can therefore condition on the action:
The key is to expand the conditional expectation over all possible actions, weighted by their probabilities under policy \(\pi\).



\[ \begin{aligned} V_\pi(s) &=\mathbb E_\pi[G_t\mid s_t=s] \\ 
&= \sum_a P(a_t =a| s_t = s)\mathbb E_\pi[G_t\mid s_t=s, a_t=a] \\
&= \sum_a \pi(a|s) \mathbb E_\pi[G_t\mid s_t=s, a_t=a]  \\
&=\mathbb E_{a\sim\pi(\cdot\mid s)} \left[ \mathbb E_\pi[G_t\mid s_t=s,a_t=a] \right] \end{aligned}\]

But the inner expectation is exactly the definition of \(Q_\pi(s,a)\).

Consequently:

\[ \boxed{ V_\pi(s) = \mathbb E_{a\sim\pi(\cdot\mid s)} [Q_\pi(s,a)] } \]

For discrete actions:

\[ V_\pi(s) = \sum_a\pi(a\mid s)Q_\pi(s,a) \]


The important point is that we are marginalizing over the possible actions.
Given the current state, the agent might choose different actions. We calculate the expected return for each possible action, then take the weighted average according to the policy.


This gives us the two fundamental relationships:

\[ \boxed{ \begin{aligned} Q_\pi(s,a) &=r(s,a)+\gamma\mathbb E_{s'}[V_\pi(s')]\ V_\pi(s) &=\mathbb E_{a\sim\pi}[Q_\pi(s,a)] \end{aligned} } \]

######  A numerical example

Suppose a robot is in state \(s\) and chooses action \(a\).

- Immediate reward: \(r(s,a)=2\).
- Discount factor: \(\gamma=0.9\).
- The environment has two possible next states.

| Next state | Transition probability | Value \(V_\pi(s')\) |
| ---------- | ---------------------- | --------------------- |
| \(s_1'\) | 0.7                    | 10                    |
| \(s_2'\) | 0.3                    | 4                     |

First, calculate the expected future value:

\[ \begin{aligned} \mathbb E[V_\pi(s')] &=0.7(10)+0.3(4)\ &=7+1.2\ &=8.2 \end{aligned} \]

Then calculate the Q-value:

\[ \begin{aligned} Q_\pi(s,a) &=2+0.9(8.2)\ &=2+7.38\ &=\boxed{9.38} \end{aligned} \]

**How the Q-value is constructed**

- Immediate reward **2.00**
- Expected future value **8.20**
- Discounted future value **7.38**
- **Q-value = 9.38**

The Q-value is not simply the immediate reward. It also accounts for the expected quality of the states that the agent may reach.

-----


##### The Law of Iterated Expectations


Using the law of iterated expectations:

\[ \begin{aligned} &\mathbb E_\pi[G_{t+1}\mid s_t,a_t]\ &= \mathbb E_{s_{t+1}\mid s_t,a_t} \left[ \mathbb E_\pi[G_{t+1}\mid s_{t+1}] \right]\ &= \mathbb E_{s_{t+1}\mid s_t,a_t} \left[ V_\pi(s_{t+1}) \right] \end{aligned} \]

Why can we do this?

The **law of iterated expectations** (also called the *tower property*) is the mathematical principle that allows us to calculate an expectation in two stages:

1. First, calculate the conditional expectation given some intermediate variable.
2. Then, average that conditional expectation over the distribution of the intermediate variable.

In our RL derivation, the intermediate variable is the **next state&#x20;**\(s_{t+1}\).

Let's build this from first principles.

- 1. First understand the law of iterated expectations

Suppose we have two random variables, \(X\) and \(Y\).

The law of iterated expectations states:

\[ \boxed{ \mathbb E[X] = \mathbb E_Y[\mathbb E[X\mid Y]] } \]

What does this mean?

Suppose you want to calculate the average income of people in a country.

You could:

- Directly calculate the average income of everyone.
- Alternatively, calculate the average income within each city, then calculate the weighted average across cities.

Mathematically:

\[ \begin{aligned} \mathbb E[X] &=\sum_y P(Y=y)\mathbb E[X\mid Y=y]\\ &=\sum_y P(Y=y)\mathbb E[X\mid Y=y] \end{aligned} \]

The second approach gives exactly the same result.

The important insight is:

**An expectation can be decomposed into conditional expectations over an intermediate random variable.**

- 2. Apply it to our RL problem

Recall the expression we want to understand:

\[ \mathbb E_\pi[G_{t+1}\mid s_t,a_t] \]

Here:

- \(G_{t+1}\): future return starting at time \(t+1\).
- \(s_t\): current state.
- \(a_t\): current action.
- \(s_{t+1}\): next state.

We want to calculate the expected future return after taking action \(a_t\) in state \(s_t\).

But there is uncertainty about which next state the environment will produce.

For example, suppose:

**Current situation**

**Current state&#x20;**\(s_t\) 

Take action \(a_t\) 

Environment transition

**Next state&#x20;**\(s_1'\)  | Probability 0.7 |  Expected future return  **10**

**Next state&#x20;**\(s_2'\)  | Probability 0.3  | Expected future return **4**

We can calculate the expected future return by considering each possible next state separately.

For the first next state:

\[ \mathbb E_\pi[G_{t+1}\mid s_{t+1}=s_1'] =10 \]

For the second next state:

\[ \mathbb E_\pi[G_{t+1}\mid s_{t+1}=s_2'] =4 \]

Then take the weighted average:

\[ \begin{aligned} &\mathbb E_\pi[G_{t+1}\mid s_t,a_t]\\ &=0.7(10)+0.3(4)\\ &=8.2 \end{aligned} \]

This is exactly the law of iterated expectations.

- 3. Now derive it mathematically

Let's introduce shorter notation:

\[ S'=s_{t+1}, \qquad G=G_{t+1} \]

The law of iterated expectations, conditional on the current state and action, gives:

\[ \boxed{ \mathbb E[G\mid s_t,a_t] = \mathbb E_{S'\mid s_t,a_t} \left[ \mathbb E[G\mid s_t,a_t,S'] \right] } \]

Notice something important: the inner conditional expectation initially conditions on **three things**:

\[ \mathbb E[G\mid s_t,a_t,s_{t+1}] \]

Why do we need all three?

Because the general law of iterated expectations says that we first condition on the intermediate variable \(s_{t+1}\), while retaining the original conditions \(s_t,a_t\).


----

##### **Bellman expectation equation for value function**

\[
\boxed{
V^\pi(s)
=
\mathbb E_{a\sim\pi(\cdot\mid s)}
\left[
r(s,a)+
\gamma\mathbb E_{s'\sim P(\cdot\mid s,a)}
[V^\pi(s')]
\right]
}
\]


Interpretation:

The expected return starting from state \(s\) consists of:
1. Choosing an action according to policy \(\pi\).
2. Receiving the immediate reward.
3. Transitioning to the next state.
4. Receiving the discounted expected future return from that state.

**The most important connection: Bellman equations are recursive**
There is a deeper idea behind all these equations.

The original definition of a value function involves the entire future trajectory:
\[
V^\pi(s_t)
=\
\mathbb E_\pi
\left[
r_t+\gamma r_{t+1}
+\gamma^2r_{t+2}+\cdots
\mid s_t
\right]
\]

Suppose we want to estimate \(V^\pi(s_t)\) by interacting with the environment.

One straightforward approach is:
1. Start at state \(s_t\).
2. Follow policy \(\pi\).
3. Collect rewards at every subsequent time step.
4. Wait until the episode terminates.
5. Calculate the discounted sum of rewards.

This is called a **Monte Carlo (MC) return estimate**.
The problem is that we must wait until the episode finishes to know the complete return.
For long episodes, this can be expensive. For continuing tasks, the episode may never terminate.


The Bellman equation transforms this long-horizon expectation into **a one-step recursive relationship**:
\[
\boxed{
V^\pi(s_t)
=\
\mathbb E_\pi[
r_t+\gamma V^\pi(s_{t+1})
]
}
\]

This is powerful because we **no longer need to explicitly calculate the entire future return every time.** We can estimate values using **one-step transitions and bootstrap from current value estimates**.

We don't need to calculate all future rewards explicitly if we already have **an estimate of the expected future return from the next state**.

That is the foundation of TD learning, SARSA, Q-learning, DQN, and many Actor-Critic methods.




###### What is bootstrapping?
In practice, we don't know the true value function \(V^\pi(s)\). We need to learn it.

Suppose we have a neural network that estimates the value function:
\[
V_\phi(s)\approx V^\pi(s)
\]

Here, \(\phi\) represents the neural network parameters.

When we observe one transition:
\[
(s_t,a_t,r_t,s_{t+1})
\]

we can construct a **one-step target**:
\[
\boxed{
y_t=r_t+\gamma V_\phi(s_{t+1})
}
\]

Then train our value network to predict this target:
\[
\boxed{
L(\phi)=
\left(
V_\phi(s_t)-y_t
\right)^2
}
\]

We use our **current estimate of the next state's value** to construct **a training target for the current state's value**.

Notice what happened:
- We observed only one immediate reward \(r_t\).
- We used our existing estimate \(V_\phi(s_{t+1})\) to represent the future.
- We used that estimate as a training target for the current state.
This is called **bootstrapping**: using an existing estimate to update another estimate.

This is the basic idea behind **Temporal Difference (TD) learning**.


**1. Identify the two estimates**

There are two estimates involved:

| Expression              | Meaning                                       | Role                         |
| ----------------------- | --------------------------------------------- | ---------------------------- |
| \(V_\phi(s_{t+1})\) | Existing estimate of the next state's value   | Used to construct the target |
| \(V_\phi(s_t)\)      | Current estimate of the current state's value | Updated toward the target    |

So:

- **An existing estimate:** \(V_\phi(s_{t+1})\).
- **Another estimate:** \(V_\phi(s_t)\).

Both are predictions from the same value function, but they correspond to different states.


**2. Numerical example**

Suppose an agent observes this transition:

\[ s_t \xrightarrow{a_t,\ r_t=2} s_{t+1} \]

Assume:

\[ \gamma=0.9 \]

Our current value network predicts:

\[ V_\phi(s_t)=5 \]

\[ V_\phi(s_{t+1})=10 \]

**Step 1. Use the existing estimate to construct the TD target.**

\[ \begin{aligned} y_t &=r_t+\gamma V_\phi(s_{t+1})\\ &=2+0.9(10)\\ &=\boxed{11} \end{aligned} \]

The network currently believes the next state is worth 10. We use that estimate to calculate a target of 11 for the current state.

**Step 2. Update the current estimate.**

Before updating:

\[ V_\phi(s_t)=5 \]

Target:

\[ y_t=11 \]

TD error:

\[ \delta_t=11-5=6 \]

For a simple tabular TD update with learning rate \(\alpha=0.1\):

\[ \begin{aligned} V(s_t) &\leftarrow V(s_t)+\alpha\delta_t\\ &=5+0.1(6)\\ &=\boxed{5.6} \end{aligned} \]


**3. Why is this called bootstrapping?**

The interesting part is that the target itself is not entirely based on observed rewards.

\[ \underbrace{y_t}_{\text{TD target}} = \underbrace{r_t}_{\text{observed reward}} + \gamma \underbrace{V_\phi(s_{t+1})}_{\text{estimated future value}} \]

The target contains another estimate produced by our own model.

In other words:

- We use our current knowledge to estimate the future.
- We use that estimated future to improve our current knowledge.
- As learning progresses, the estimates can become more accurate.

There is a recursive dependency.

**4. Contrast with Monte Carlo learning**

This makes the distinction between MC and TD especially clear.

**Monte Carlo:**

\[ V(s_t)\leftarrow G_t \]

The target is the actual sampled return:

\[ G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots \]

It does not use an existing value estimate to construct the target.

**Temporal Difference:**

\[ V(s_t)\leftarrow r_t+\gamma V_\phi(s_{t+1}) \]

The target uses an existing estimate of the next state's value.

|                                    | Monte Carlo | TD                    |
| ---------------------------------- | ----------- | --------------------- |
| Target uses observed rewards       | Yes         | Yes, immediate reward |
| Target uses estimated future value | No          | Yes                   |
| Bootstrapping                      | No          | Yes                   |

**5. One subtle but important point**

In the example, I used a tabular update. With a neural network, the situation is slightly more complex.

We have:

\[ V_\phi(s_t)=f_\phi(s_t) \]

\[ V_\phi(s_{t+1})=f_\phi(s_{t+1}) \]

Both predictions share the same parameters \(\phi\).

A typical TD update treats the target as a constant during the gradient update (often using a stop-gradient operation):

\[ L(\phi)= \left[ V_\phi(s_t) - \operatorname{stopgrad} \left(r_t+\gamma V_\phi(s_{t+1})\right) \right]^2 \]

This prevents the gradient from simultaneously moving the target through the next-state prediction in this basic TD formulation.

**The takeaway:**

When we say "using an existing estimate to update another estimate":

- Existing estimate = our current prediction of the next state's future return.
- Another estimate = our current prediction of the current state's future return.

We use the former to improve the latter.

This is the fundamental mechanism behind TD learning and a major reason RL algorithms can learn without waiting for complete episodes.


----

##### The Markov property
Now comes the Markov property.

In a Markov Decision Process, once we know the next state \(s_{t+1}\), the future evolution depends on that state (and the policy), not on the previous history.




**Why can we condition only on \(s_{t+1}\) when calculating V?**

Timeline of an MDP
| Time  | \(t\)    | \(t+1\)    | 
|-------|----------|------------|
|State  | \(s_t\)  |\(s_{t+1}\) |
|Agent selects action  using its policy|\(a_t\sim\pi(\cdot\mid s_t)\) | \(a_{t+1}\sim\pi(\cdot\mid s_{t+1})\) |
|Environment transition| \(P(s_{t+1}\mid s_t,a_t)\)| Future rewards and transitions  |
|Now the agent observes | \(s_{t+1}\) | |


The important point is that, under a **stationary Markov policy**:
\[\pi(a_{t+1}\mid s_{t+1},\text{history})=\pi(a_{t+1}\mid s_{t+1})\]

Once we know \(s_{t+1}\):
- The policy determines the distribution of the next action.
- The environment determines the next-state distribution given that action.
- The same process continues recursively.

The previous state \(s_t\) and action \(a_t\) do not provide additional information about future evolution.

Therefore:

\[ \boxed{ \mathbb E_\pi[G_{t+1}\mid s_t,a_t,s_{t+1}] = \mathbb E_\pi[G_{t+1}\mid s_{t+1}] } \]

The right-hand side is precisely the definition of the state-value function:

\[ V^\pi(s_{t+1}) = \mathbb E_\pi[G_{t+1}\mid s_{t+1}] \]


Substituting:

\[ \begin{aligned} &\mathbb E_\pi[G_{t+1}\mid s_t,a_t]\\ &= \mathbb E_{s_{t+1}\mid s_t,a_t} \left[ \mathbb E_\pi[G_{t+1}\mid s_t,a_t,s_{t+1}] \right]\\ &= \mathbb E_{s_{t+1}\mid s_t,a_t} \left[ \mathbb E_\pi[G_{t+1}\mid s_{t+1}] \right]\\ &= \boxed{ \mathbb E_{s_{t+1}\mid s_t,a_t} [V^\pi(s_{t+1})] } \end{aligned} \]

That's the complete derivation.

- 4. Understand the difference between the two expectations

This is probably the most important distinction to remember.

| Expression                                               | Meaning                                                         |
| -------------------------------------------------------- | --------------------------------------------------------------- |
| \(\mathbb E_\pi[G_{t+1}\mid s_t,a_t]\)               | Expected future return after taking the current action          |
| \(\mathbb E_\pi[G_{t+1}\mid s_{t+1}]\)              | Expected future return when the next state is already known     |
| \(V_\pi(s_{t+1})\)                                    | A function representing that conditional expected future return |
| \(\mathbb E_{s_{t+1}\mid s_t,a_t}[V^\pi(s_{t+1})]\) | Average the next-state values over all possible next states     |

Think of it as two levels of uncertainty:

**Level 1: Uncertainty about the next state**

The environment may transition to different states.

\[ s_t,a_t\longrightarrow s_{t+1} \]

**Level 2: Uncertainty about future actions and rewards**

Even after knowing the next state, future actions and rewards may be stochastic.

\[ s_{t+1}\longrightarrow G_{t+1} \]

**Combine both levels**

First calculate expected future return for each next state, then average over possible next states.

\[ \mathbb E_{s_{t+1}}[V^\pi(s_{t+1})] \]


#### 4. **Bellman expectation equation for the Q-function**

How this connects to the Bellman equation

We can now return to the Q-function.

Starting with:

\[ Q_\pi(s_t,a_t) = r(s_t,a_t) + \gamma\mathbb E_\pi[G_{t+1}\mid s_t,a_t] \]

We have just proved that:

\[ \mathbb E_\pi[G_{t+1}\mid s_t,a_t] = \mathbb E_{s_{t+1}\mid s_t,a_t} [V^\pi(s_{t+1})] \]


Substitute the result from Step 3 into the expression from Step 2:

\[ Q_\pi(s_t,a_t) = r(s_t,a_t) + \gamma \mathbb E_{s_{t+1}\sim P(\cdot\mid s_t,a_t)} [ V_\pi(s_{t+1}) ] \]

Dropping the time subscripts gives the familiar Bellman expectation equation:

**Bellman expectation equation**

\[ \boxed{ Q_\pi(s,a) = r(s,a)+ \gamma\mathbb E_{s'\sim P(\cdot\mid s,a)} [V_\pi(s')] } \]

where:

\[ V_\pi(s') = \mathbb E_{a'\sim\pi(\cdot\mid s')} [Q_\pi(s',a')] \]



Substituting the second equation into the first:
\[
\boxed{
Q^\pi(s,a)
=\
r(s,a)+
\gamma
\mathbb E_{\substack{s'\sim P(\cdot\mid s,a)\\
a'\sim\pi(\cdot\mid s')}}
[Q^\pi(s',a')]
}
\]


**Interpretation:** **Q-value** =  **Immediate reward + discounted future value**

The expected return of taking action \(a\) in state \(s\) consists of:
1. Immediate reward \(r(s,a)\).
2. Discounted expected future return, after transitioning to \(s'\) and choosing the next action according to policy \(\pi\).

\[ Q_\pi(s,a)=r(s,a)+\gamma\mathbb E[V_\pi(s')] \]


This is the Bellman expectation equation.


Notice what happens:
- The policy distribution appears in \(V^\pi(s')\).
- The transition distribution appears in the outer summation.
- The reward is represented by its expected value \(r(s,a,s')\).
The reward distribution is not explicitly visible because its expectation has already been calculated.

This is why you may encounter RL explanations that explicitly discuss only policy and transition distributions.



The derivation relies on two different mathematical ideas:

| Mathematical concept         | What it does                                                                                                         |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Law of iterated expectations | Decomposes the expected future return by conditioning on the next state                                              |
| Markov property              | Allows us to replace the future return conditioned on the entire history with one conditioned only on the next state |

They are related, but they are **not the same assumption**. The law of iterated expectations is a general probability identity; the Markov property justifies the simplification that makes the inner conditional expectation equal to \(V^\pi(s_{t+1})\).

- 6. One knowledge-check question

Suppose an agent is in state \(s\), takes action \(a\), and the environment can transition to three possible next states:

| Next state | Probability | \(V^\pi(s')\) |
| ---------- | ----------- | --------------- |
| \(s_1'\) | 0.2         | 10              |
| \(s_2'\) | 0.5         | 6               |
| \(s_3'\) | 0.3         | 2               |

What is:

\[ \mathbb E_{s'\mid s,a}[V^\pi(s')] \]

And why is this quantity not simply \(V^\pi(s_1')\)?

The key is to distinguish **the value of a particular next state** from **the expected value across all possible next states**.


----








**Summary: The derivation in four steps**

```
1. Start with the Q-function:
   Expected sum of all future discounted rewards.

2. Separate the first reward:
   Immediate reward + discounted future return.

3. Recognize the future return:
   Its expectation, conditional on the next state,
   is the V-function of that next state.

4. Apply the law of iterated expectations:
   Average V(s') over possible next states.
```



The mathematical progression is:

\[ \begin{aligned} Q_\pi(s,a) &=\mathbb E_\pi[r(s,a)+\gamma G_{t+1}\mid s,a]\ &=r(s,a)+\gamma\mathbb E_{s'}[ \mathbb E_\pi[G_{t+1}\mid s'] ]\ &=r(s,a)+\gamma\mathbb E_{s'}[V_\pi(s')] \end{aligned} \]

*Technical note:* This derivation assumes a Markov decision process and a stationary policy, with a deterministic reward function \(r(s,a)\). If rewards are stochastic, replace \(r(s,a)\) with the expected immediate reward \(\mathbb E[R_{t+1}\mid s,a]\). For a finite-horizon problem, the value functions also depend on time, and the recursion terminates at the horizon.

**My recommendation:** Make sure you understand the transition from Step 2 to Step 3. That is the heart of the derivation: we replace the complicated future trajectory with a value function evaluated at the next state. This is what makes recursive Bellman equations possible.





Combining them:

\[ \boxed{ Q_\pi(s,a) = r(s,a) + \gamma \mathbb E_{s',a'} [ Q_\pi(s',a') ] } \]

This is the Bellman expectation equation for the Q-function.

Here, \(\gamma\) is the discount factor. The lecture  uses an undiscounted finite-horizon expression, so you can think of \(\gamma=1\) for that formulation.

The important conceptual connection is:

- The original trajectory objective describes the total reward over an entire episode.
- The Q-function summarizes expected return from a particular state-action pair.
- The Bellman equation expresses that return recursively in terms of immediate reward and future value.


The derivation comes from one simple but powerful idea:

**The total future return can be split into two parts: the reward we receive immediately, plus the discounted return we expect to receive afterward.**

The Bellman equation is essentially this decomposition written in terms of conditional expectations.





#### 5. **Bellman expectation vs. Bellman optimality**

The distinction is:
- **Bellman expectation equations**: evaluate a given policy \(\pi\). The next action is selected according to the existing policy \(\pi\).
- **Bellman optimality equations**: describe the optimal value achievable by choosing the best actions. The next action is selected to maximize the future Q-value.


You will encounter two similar-looking equations in RL.

**A. Bellman optimality equation for Q-function**

|Equation| Equation                                                            | Meaning                                                    |
|------------| ------------------------------------------------------------------- | ---------------------------------------------------------- |
| Bellman expectation equation| \(Q_\pi(s,a)=r(s,a)+\gamma\mathbb E_{s'}[V_\pi(s')]\)            |  evaluate a fixed policy |
|Bellman optimality equation | \(Q^*(s,a)=r(s,a)+\gamma\mathbb E_{s'}[\max_{a'}Q^*(s',a')]\) | evaluate the optimal policy   |


Why max instead of expectation?

Because the optimal policy chooses the action with the highest expected future return.


This distinction is fundamental to understanding the difference between policy evaluation and policy improvement, and eventually Q-learning.


**B. Bellman optimality equation for value function**

Similarly:
\[
\boxed{
V^*(s)
=\
\max_a
\left[
r(s,a)+
\gamma\mathbb E_{s'\sim P(\cdot\mid s,a)}
[V^*(s')]
\right]
}
\]

This says:

The optimal value of state \(s\) is the maximum expected return among all possible first actions, assuming optimal behavior afterward.

The relationship between optimal V and Q is:
\[
\boxed{
V^*(s)=\max_a Q^*(s,a)
}
\]

This is different from the policy-specific relationship:
\[
V^\pi(s)=\mathbb E_{a\sim\pi(\cdot\mid s)}
[Q^\pi(s,a)]
\]


The two Bellman expectation equations are mathematically equivalent representations of policy evaluation: one uses \(Q^\pi\), and the other uses \(V^\pi\).


----


### The big picture: 
#### Why this derivation matters

Step 1 :  **Trajectory-level objective**

\[ J(\theta)=\mathbb E_\tau[\sum_t r(s_t,a_t)] \]

Evaluate the expected reward of complete trajectories.

Step 2 :  **Condition on the initial state and action**

\[ \mathbb E_{s_1}\mathbb E_{a_1}[\text{immediate + future rewards}] \]

Separate the first decision from what happens afterward.

Step 3 : **Define the Q-function**

\[ Q_\pi(s,a)=\mathbb E_\pi[\text{return}\mid s,a] \]

Summarize all expected future rewards in one function.

Step 4 : **Rewrite the objective**

\[ J(\theta)=\mathbb E_{s_1,a_1}[Q_\pi(s_1,a_1)] \]

Now the objective is expressed in terms of state-action values.

**One subtle but important point**

You might wonder: if knowing \(Q_\pi(s,a)\) makes policy improvement easier, why don't we simply calculate Q for every state-action pair?

Because in realistic problems:

- The state space may be enormous or continuous.
- The environment transition probabilities may be unknown.
- Future trajectories are stochastic.
- Computing exact expected returns may be computationally infeasible.

This is why RL algorithms learn or estimate Q-functions from sampled experience.

For example:

- **DQN:** Learns an approximation \(Q_\phi(s,a)\) using a neural network.
- **Policy Gradient:** Uses estimates of returns or Q-values to guide policy parameter updates.
- **Actor-Critic:** Uses a critic to estimate value information and an actor to update the policy.

These are different ways of exploiting the same underlying idea.






#### Check your understanding

Consider this question:

Suppose the agent is in state \(s\), and it can choose between two actions:

\[ Q_\pi(s,a_1)=10 \]

\[ Q_\pi(s,a_2)=4 \]

Assume these Q-values are exact.

**Why is it reasonable to increase the probability of choosing&#x20;**\(a_1\)**, rather than&#x20;**\(a_2\)**?**

Think about the relationship between:

1. Immediate reward.
2. Expected future reward.
3. Expected total return.

The most important insight to retain from this lecture is:

**The Q-function converts a long-horizon decision-making problem into an action-evaluation problem: how good is this action, given the current state, assuming we follow policy&#x20;**\(\pi\)**&#x20;afterward?**



----

#### **Value function vs Q function**:


| Function         | Meaning                                | What is given? |	What is averaged? |
| ---------------- | -------------------------------------- | ---------------- |-------------------------------------- |
| \(V_\pi(s)\)   | How good is this state?                | Current state \(s\) |  Actions selected by policy and future transitions | 
| \(Q_\pi(s,a)\) | How good is this action in this state? | Current state \(s\) and current action \(a\) |  Future transitions and subsequent actions |

**The value function can be expressed in terms of the Q-function:**

\[ \boxed{ V_\pi(s) = \mathbb E_{a\sim\pi(a\mid s)} [Q_\pi(s,a)] } \]

The key idea is:
The value of a state is the expected return when we follow policy \(\pi\). Since the policy determines which action we take, we can calculate this expectation by averaging the Q-values of all possible actions, weighted by their probabilities under the policy.


This equation is extremely important.


- The Q-function evaluates a particular action. 
- The V-function averages over the actions that the policy might choose.



Yes. Your intuition is correct: **the relationship between the value function and Q-function follows from the Law of Total Expectation (also called the Law of Iterated Expectations)**, which is closely related to marginalization using the chain rule of probability.

The key idea is:

> The value of a state is the expected return when we follow policy \(\pi\). Since the policy determines which action we take, we can calculate this expectation by averaging the Q-values of all possible actions, weighted by their probabilities under the policy.

Let's derive it step by step.

**1. Start from the definitions**

The state-value function is:

\[ V^\pi(s) = \mathbb E_\pi[G_t\mid s_t=s] \]

It means: the expected return starting from state \(s\), following policy \(\pi\).

The action-value function is:

\[ Q^\pi(s,a) = \mathbb E_\pi[G_t\mid s_t=s,a_t=a] \]

It means: the expected return starting from state \(s\), taking action \(a\) first, and following policy \(\pi\) afterward.

Notice that the only difference is the additional condition \(a_t=a\).

**2. Apply the Law of Total Expectation**

We know that, given the current state \(s_t=s\), the policy determines a probability distribution over possible actions:

\[ a_t\sim\pi(\cdot\mid s_t=s) \]

We can therefore decompose the expectation over returns according to the possible actions:

\[ \boxed{ \mathbb E[G_t\mid s_t=s] = \sum_a P(a_t=a\mid s_t=s) \mathbb E[G_t\mid s_t=s,a_t=a] } \]

This is the conditional form of the Law of Total Expectation.

Now substitute the definitions:

- \(P(a_t=a\mid s_t=s)=\pi(a\mid s)\)
- \(\mathbb E[G_t\mid s_t=s,a_t=a]=Q^\pi(s,a)\)
- \(\mathbb E[G_t\mid s_t=s]=V^\pi(s)\)

We obtain:

\[ V^\pi(s) = \sum_a\pi(a\mid s)Q^\pi(s,a) \]

Or, in expectation notation:

\[ \boxed{ V^\pi(s) = \mathbb E_{a\sim\pi(\cdot\mid s)} [Q^\pi(s,a)] } \]

That's the complete derivation.

**3. Understand it through probability marginalization**

You mentioned the Law of Total Probability and marginalization. Let's connect them more explicitly.

Suppose we have a random variable \(G_t\), representing the return, and a random variable \(A_t\), representing the action.

We want to calculate:

\[ \mathbb E[G_t\mid S_t=s] \]

The joint conditional distribution of return and action can be factorized using the probability chain rule:

\[ P(G_t,A_t\mid S_t=s) = P(G_t\mid A_t,S_t=s) P(A_t\mid S_t=s) \]

To obtain the marginal distribution of the return, sum over all possible actions:

\[ P(G_t\mid S_t=s) = \sum_a P(G_t\mid A_t=a,S_t=s) P(A_t=a\mid S_t=s) \]

Then calculate the expectation:

\[ \begin{aligned} V^\pi(s) &= \mathbb E[G_t\mid S_t=s]\\ &= \sum_g gP(G_t=g\mid S_t=s)\\ &= \sum_a\pi(a\mid s) \mathbb E[G_t\mid S_t=s,A_t=a]\\ &= \sum_a\pi(a\mid s)Q^\pi(s,a) \end{aligned} \]

This is exactly the same result, expressed through probability marginalization.

For continuous action spaces, replace the summation with an integral:

\[ V^\pi(s) = \int_{\mathcal A} \pi(a\mid s)Q^\pi(s,a)\,da \]

**4. Numerical example**

Suppose an agent is in state \(s\), and its policy can choose three actions:

| Action  | Policy probability | Q-value |
| ------- | ------------------ | ------- |
| Left    | 0.2                | 3       |
| Right   | 0.5                | 10      |
| Forward | 0.3                | 5       |

The state-value function is:

\[ \begin{aligned} V^\pi(s) &= 0.2\times3+ 0.5\times10+ 0.3\times5\\ &=0.6+5+1.5\\ &=\boxed{7.1} \end{aligned} \]

Interpretation: 7.1 is the expected return under this policy, not necessarily the return from any one action.

**5. Important conceptual distinction**

This relationship reveals something fundamental about the two functions:

**Q-function: evaluates individual actions**

\[ Q^\pi(s,a) \]

How good is it to take action \(a\) in state \(s\), then follow policy \(\pi\)?

**Value function: evaluates the policy's behavior in a state**

\[ V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a) \]

How good is it to start in state \(s\) and let policy \(\pi\) choose actions?

This also explains why the value function depends on the policy. Change the action probabilities, and the weighted average of Q-values changes—even if the environment and the Q-values being evaluated remain fixed.

One useful connection to remember for your next lectures:

- **Value-based methods**, such as DQN, estimate \(Q(s,a)\) to select good actions.
- **Actor-Critic methods** often use an actor to represent \(\pi(a\mid s)\) and a critic to estimate \(V^\pi(s)\) or \(Q^\pi(s,a)\).

The relationship between \(V\) and \(Q\) is therefore not an arbitrary definition. It is a direct consequence of probability theory: **condition on the action, calculate the conditional expectation, then average over the action distribution.**







### Using Q-functions and value functions
**How do we use Q-functions and value functions to improve a policy?**

The lecture introduces two important ideas.

#### Idea 1: Greedy policy improvement

If we know the Q-function of the current policy, we can select the action with the highest Q-value:

\[ \pi'(a\mid s)= \begin{cases} 1 & a=\arg\max_a Q_\pi(s,a) \\
 0 & \text{otherwise}  \\
\end{cases} \]

- This produces a greedy policy that is at least as good as the original policy under the standard policy-improvement assumptions.
- and it does not matter what \(pi\) us

#### Idea 2: compute gradient to Increase the probability of better-than-average actions

Recall:

\[ V_\pi(s)= \mathbb E_{a\sim\pi(a\mid s)} [Q_\pi(s,a)] \]

Therefore, if:

\[ Q_\pi(s,a)>V_\pi(s) \]

then the action is **better than average** under the current policy.

We can improve the policy by increasing the probability of selecting that action.

This leads to a fundamental RL principle:

Increase the probability of actions that perform better than the current policy's average, and decrease the probability of worse actions.

This intuition will become important when studying policy gradients, advantage functions, and actor-critic algorithms.





----------

##  Part 5 - Types of RL Algorithms

The lecture introduces four major categories of RL algorithms.

The objective is:

\[ \boxed{ \theta^* = \arg\max_\theta \mathbb E_{\tau\sim p_\theta(\tau)} \left[ \sum_{t=1}^{H}r(s_t,a_t) \right] } \]



### 5.1 Four major algorithm families



#### 1\. Policy Gradient： Direct policy optimization

Directly differentiates the expected reward objective and updates policy parameters. 


\[ \theta\leftarrow\theta+\alpha\nabla_\theta J(\theta) \]

Main idea: Learn the policy directly.

#### 2\. Value-based RL ：Value estimation

Estimates the value function or Q-function of the optimal policy.
(No explicit parameterized policy is required)


Main idea: Learn which actions are best, then select actions based on their estimated values.



#### 3\. Actor-Critic : Policy + Value

Combines policy optimization with value-function estimation.
estimate value function or Q-function of the current policy, use it to improve policy

- Actor: Selects actions.
- Critic: Evaluates the current policy.

Main idea: Use value estimates to guide policy improvement.

#### 4\. Model-based RL : Learn environment dynamics

Estimates the transition model:

\[ p(s_{t+1}\mid s_t,a_t) \]

Then uses the learned model for 
- planning(no explicit policy) 
- policy improvement 
- learning a value function.

Main idea: Learn how the environment works before using that knowledge to make better decisions.



**Comparing the four families**

| Family          | What is learned?        | How is the policy improved?        |
| --------------- | ----------------------- | ---------------------------------- |
| Policy Gradient | Policy                  | Gradient ascent on expected reward |
| Value-based     | Optimal Q/V function    | Select better-valued actions       |
| Actor-Critic    | Policy + value function | Critic guides actor                |
| Model-based     | Environment dynamics    | Planning or policy optimization    |


### 5.2 Model-based RL: Three approaches

The lecture further divides model-based RL into three approaches.

| Approach          | Mechanism                                                                  | Examples / techniques                                             |
| ----------------- | -------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Planning directly | Just use the model to plan (no policy), to search for optimal actions                                | - Trajectory optimization/optimal control(primarily in continuous spaces),essentially backpropagation to optimize over actions, - Discrete planning in discrete action spaces – e.g.,Monte Carlo Tree Search |
| Backpropagation   | Backpropagate gradients through the learned model into the policy          | Differentiable dynamics models                                    |
| Value learning    | Use the model to estimate value functions or generate simulated experience | Dynamic programming, Generate simulated experience for model-free learner                           |

One important distinction:

Model-based RL does not necessarily require an explicit learned policy. Some approaches directly plan actions using the model.



### 5.3 Why are there so many RL algorithms?

There is no single algorithm that performs best in every environment.

The lecture highlights three major comparison dimensions.

#### Different tradeoffs

##### 1. Sample efficiency

Sample efficiency measures: **How many samples(environment interactions) are required to obtain a good policy?**

Most important distinction: **whether an algorithm is on-policy or off-policy?**

- Off policy: able to improve the policy without generating new samples from that policy
- On policy: each time the policy is changed, even a little bit, we need to generate new samples


**On-policy learning vs Off-policy learning**
- On-policy learning

An on-policy algorithm needs samples generated by its current policy.

When the policy changes, even slightly, it generally needs to generate new samples.
New policy → New samples
Less sample-efficient

- Off-policy learning

An off-policy algorithm can improve its policy using samples generated by a different policy.

This means it can reuse previously collected experience.

  - Reuse old experience
  - More sample-efficient

The lecture presents an approximate ordering:

| Algorithm family               | Relative sample efficiency |
| ------------------------------ | -------------------------- |
| Model-based deep RL            | Higher                     |
| Off-policy Q-function learning | Higher                     |
| Actor-Critic                   | Intermediate               |
| On-policy policy gradient      | Lower                      |
| Evolutionary / gradient-free   | Lower                      |

This is a conceptual comparison from the lecture, not a universal performance ranking.

An important engineering insight:

Why would we choose an algorithm that requires more samples?

Because:

\[ \boxed{\text{Wall-clock time}\neq\text{Sample efficiency}} \]

An on-policy algorithm might be easier to implement or more stable in a particular setting, even if it requires more environment interactions.

The actual cost depends on the environment, simulator speed, hardware, and algorithm implementation.

##### 2. Stability and ease of use

The lecture raises three important questions:

1. Does the algorithm converge?
2. If it converges, what does it converge to?
3. Does it converge reliably across different runs?

This is a major difference between supervised learning and reinforcement learning.

- In supervised learning, **gradient descent** is the dominant optimization approach.
- In RL, many algorithms **do not directly** perform gradient descent on the expected reward objective.

Consider three examples.

| Method                 | What is optimized?        | Main concern                                                           |
| ---------------------- | ------------------------- | ---------------------------------------------------------------------- |
| Q-learning             | fixed point iteration     |                              |
| Value-function fitting | Bellman error             | Minimizing Bellman error does not necessarily maximize expected reward |
| Model-based RL         | Model prediction error    | A more accurate model does not guarantee a better policy               |
| Policy Gradient        | Expected reward objective | Often relatively sample-inefficient                                    |

Let's understand each one.

**A. Value-function fitting**

At best, value-function fitting minimizes Bellman error.

However:

\[ \text{Bellman error minimization} \neq \text{Expected reward maximization} \]

Furthermore, many popular deep RL value-fitting algorithms are not guaranteed to converge in nonlinear function approximation settings.

**B. Model-based RL**

The model is trained to minimize prediction error.

A model can converge to a good approximation of the environment dynamics.

However:

\[ \text{Better model} \not\Rightarrow \text{Better policy} \]

For example, small prediction errors in ordinary states may be less important than errors in states where the agent makes critical decisions.

**C. Policy Gradient**

Policy Gradient is the method among these three that directly performs gradient ascent on the true expected reward objective.

However, the lecture points out that it is often the least sample-efficient.

This creates a fundamental trade-off between direct objective optimization and sample efficiency.

#### Different assumptions
- Stochastic or deterministic?
- Continuous or discrete?
- Episodic or infinite horizon?
#### Different things are easy or hard in different settings
- Easier to represent the policy?
- Easier to represent the model?

### Specific RL Algorithms Mentioned in the Lecture





The lecture introduces several algorithms that will be explored in subsequent lectures.

| Category        | Algorithms                   | Key idea                                    |
| --------------- | ---------------------------- | ------------------------------------------- |
| Value-based     | Q-learning, DQN              | Learn action values                         |
| Value-based     | Temporal Difference Learning | Update estimates using bootstrapped targets |
| Value-based     | Fitted Value Iteration       | Iteratively fit value functions             |
| Policy Gradient | REINFORCE                    | Optimize policy using sampled returns       |
| Policy Gradient | Natural Policy Gradient      | Account for policy distribution geometry    |
| Policy Gradient | PPO /GRPO                    | Constrain policy updates                    |
| Actor-Critic    | Asynchronous advantage actor-critic (A3C)   | Asynchronous actor-critic learning          |
| Actor-Critic    | Soft actor-critic (SAC)     | Maximum-entropy actor-critic learning       |
| Model-based     | Dyna(“Dyna-like” methods such as MBPO)                       | Combine real and simulated experience       |
| Model-based     | MuZero                       | Learn a model useful for planning           |


### Two research examples

#### Example 1: Atari games

Mnih et al., Playing Atari with Deep Reinforcement Learning (2013).

- Value-based RL.
- Q-learning.
- Convolutional neural networks.

Demonstrates how deep learning can approximate Q-functions from high-dimensional visual observations.

[Successfully taught humanoid robot 'Figure 02' to walk like a human, and a creepy video of a large number of robots marching - GIGAZINE](https://images.openai.com/static-rsc-4/VxKVlizoSsHFvNOpM0ew8l1Y26vYC9t4zRjpyDO4oBNne_DuoDQT4OCeXZ0yABm20UTdiImpmbPTeZWjfyz14bfu4XRpoKFQQarz2qgHRGvW-YqjZv6jWYnJwSMuxg2as2zeAVYFUl_PBjA8_p4kzs0X1HTxI7wX5HtCQzebULo?purpose=inline)

#### Example 2: Learning to walk

Schulman et al. (2016), High-Dimensional Continuous Control Using Generalized Advantage Estimation.

- Policy Gradient.
- Generalized Advantage Estimation (GAE).
- Trust Region Policy Optimization (TRPO).

Demonstrates policy optimization in high-dimensional continuous control.



## Summary

### Connecting the concepts: The complete RL picture

Let's connect all five parts into one conceptual framework.

- MDP : States · Actions · Transitions · Rewards
- Policy : \(\pi_\theta(a\mid s)\) , Select actions given states
- Trajectory Distribution : \(p_\theta(\tau)\), Generate experience through environment interaction
- Expected Reward : \(J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]\), Evaluate long-term performance
  - Value / Q : Estimate how good states and actions are
  - Dynamics Model : Estimate how the environment behaves
- Policy Improvement : Improve the policy and repeat the process

The four algorithm families differ mainly in which components they explicitly learn and how they use those components to improve the policy.

### Key Takeaways
If you remember only ten things from this lecture, remember these:

1. MDP provides the mathematical framework for sequential decision-making.
2. Markov Property means the next state depends only on the current state and action.
3. Policy defines how an agent selects actions.
4. Trajectory Distribution describes the probability of generating a sequence of interactions.
5. RL Objective maximizes expected long-term reward, not just immediate reward.
6. State-Action Marginal allows us to express expected reward using probability distributions.
7. Value Function evaluates how good a state is.
8. Q-function evaluates how good an action is in a particular state.
9. Policy Improvement increases the probability of better actions.
10. RL Algorithm Families differ in how they estimate outcomes and improve policies.

### The three most important equations

These are worth memorizing because they form the foundation for subsequent RL topics.

1\. Policy and environment generate trajectories

\[ p_\theta(\tau)=p(s_1) \prod_{t=1}^{H} \pi_\theta(a_t\mid s_t) p(s_{t+1}\mid s_t,a_t) \]

2\. The RL objective

\[ J(\theta)= \mathbb E_{\tau\sim p_\theta(\tau)} \left[\sum_{t=1}^{H}r(s_t,a_t)\right] \]

3\. Relationship between Value and Q-functions

\[ V_\pi(s)= \mathbb E_{a\sim\pi(a\mid s)} [Q_\pi(s,a)] \]

### Knowledge Check

I recommend testing your understanding before moving to the next lecture.

RL Fundamentals Quiz

0/5 answered

1\. Why do we need a Markov Decision Process instead of a Markov Chain for RL?

An MDP supports actions and rewards, while a Markov Chain only models state transitions.

An MDP always has a continuous state space.

A Markov Chain cannot model stochastic environments.

2\. Why do we optimize expected long-term reward instead of immediate reward?

Immediate rewards are always negative.

An action can have good immediate consequences but harmful future consequences.

Long-term rewards are deterministic.

3\. What does the Q-function represent?

The probability of visiting a state.

The immediate reward of an action only.

The expected future reward from taking an action in a state and following a policy.

4\. What is the key difference between on-policy and off-policy learning?

On-policy uses neural networks; off-policy uses linear models.

Off-policy can reuse samples generated by another policy; on-policy generally requires fresh samples from the current policy.

On-policy is always more sample-efficient.

5\. Why can a better learned environment model still produce a worse policy?

Model accuracy and policy quality are different objectives; errors in important decision regions can be consequential.

A model cannot predict future states.

Model-based RL does not use rewards.

Submit answers

### Recommended learning path for the next lectures

Based on this lecture's concepts, I suggest the following order:

| Priority | Topic                                      | Why it matters                                            |
| -------- | ------------------------------------------ | --------------------------------------------------------- |
| 1        | Bellman Equation                           | Connects value functions with recursive reward estimation |
| 2        | Dynamic Programming                        | Understands how optimal value functions can be computed   |
| 3        | Monte Carlo & Temporal Difference Learning | Understands different ways to estimate returns            |
| 4        | Q-learning and DQN                         | Understands value-based RL                                |
| 5        | Policy Gradient / REINFORCE                | Understands direct policy optimization                    |
| 6        | Actor-Critic / PPO                         | Combines value estimation and policy optimization         |
| 7        | SAC                                        | Understands maximum-entropy RL and continuous control     |
| 8        | Model-based RL                             | Understands planning and learned dynamics                 |

My recommendation: Pay particular attention to the relationship between \(Q_\pi(s,a)\), \(V_\pi(s)\), and policy improvement. These three concepts are the mathematical bridge connecting value-based RL, policy gradients, and actor-critic methods.

The next natural step is to derive the Bellman Equation from the definitions of V and Q, rather than simply memorizing it. That derivation will make the subsequent RL algorithms much easier to understand.

Source: Uploaded CS 185/285 lecture, Reinforcement Learning Basics, Sergey Levine, UC Berkeley. This summary follows the lecture's formulations and scope.&#x20;


