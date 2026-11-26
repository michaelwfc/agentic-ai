# Lecture 6 Tutorial: Actor-Critic Methods

UC Berkeley · CS 285 / CS 185 · Instructor: Sergey Levine · Based on lec-6.pdf (33 pages)

This tutorial follows the structure and mathematical development of the lecture. The goal is not simply to memorize the Actor-Critic algorithm, but to understand why it was developed, how its mathematical components work, and how it leads to practical algorithms such as A2C, A3C, GAE, PPO, and SAC.

The central question of this lecture is:

> How can we improve policy-gradient methods by learning to estimate how good a state or action is, instead of relying entirely on sampled rewards?

This lecture builds on the REINFORCE and Policy Gradient concepts from previous lectures.

## 1. Learning roadmap

The 33-page lecture is organized into five parts.

1. Part 1 — Improving Policy Gradients with Value Functions

   Pages 2–6

   Introduces state-value functions, action-value functions, and advantage functions. Explains why value-based estimates can reduce policy-gradient variance.
2. Part 2 — Policy Evaluation

   Pages 7–14

   Explains how to learn a value function using Monte Carlo estimation and bootstrapping.
3. Part 3 — Basic Actor-Critic

   Pages 15–19

   Combines a policy network (actor) and a value network (critic), including batch and online implementations.
4. Part 4 — On-Policy Actor-Critic and GAE

   Pages 20–25

   Develops n-step returns, the bias-variance trade-off, Generalized Advantage Estimation (GAE), and its connection to PPO.
5. Part 5 — Off-Policy Actor-Critic

   Pages 26–33

   Introduces replay buffers, Q-function estimation, reparameterization gradients, and Soft Actor-Critic (SAC).

### Prerequisites

Before studying this lecture, you should understand:

| Concept         | What you should already know                  |
| --------------- | --------------------------------------------- |
| MDP             | States, actions, rewards, transitions         |
| Policy          | \(\pi_\theta(a\mid s)\)                    |
| Return          | Cumulative future rewards                     |
| Value function  | Expected return from a state                  |
| Q-function      | Expected return from a state-action pair      |
| Policy Gradient | \(\nabla_\theta \log\pi_\theta(a\mid s)\) |
| REINFORCE       | Using sampled returns to optimize a policy    |

One important connection: Lecture 5 introduced the idea of subtracting a baseline from the policy-gradient estimator. Lecture 6 develops that idea into a learned value function and eventually an entire Actor-Critic architecture.

# Part 1. Improving Policy Gradients with Value Functions

## 2. Motivation: Why do we need Actor-Critic?

Let's start with the problem that REINFORCE tries to solve.

The REINFORCE policy-gradient estimator is:

\[ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)}) \hat Q_t^{(i)} \]

Where:

- \(N\): number of sampled trajectories.
- \(H\): trajectory horizon.
- \(s_t^{(i)}\): state at timestep \(t\).
- \(a_t^{(i)}\): action at timestep \(t\).
- \(\hat Q_t^{(i)}\): sampled reward-to-go.



**The reward-to-go**: 
A sampled reward-to-go is one realization,for a particular trajectory \(i\)

\[ \hat Q_t^{(i)} = \sum_{t'=t}^{H} r(s_{t'}^{(i)},a_{t'}^{(i)}) \]

It represents the actual cumulative future rewards observed after taking action \(a_t\).
estimate of expected reward if we take action \(a_t^{(i)}\) and \(s_t^{(i)}\)


**Can we get a better estimate?**
**True epected reward-to-go**
the expectation generally involves **both the policy distribution and the environment's transition distribution**, as well as **the reward distribution** if rewards are stochastic.

\[ Q(s_t,a_t) = \sum_{t'=t}^{H} r(s_{t'}^{(i)},a_{t'}^{(i)}) \]

The REINFORCE policy-gradient estimator become:

\[ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)}) Q(s_t^{(i)},a_t^{(i)}) \]




### Why is the expected reward-to-go better than the sampled reward-to-go?

**The problem with reward-to-go**

Imagine a robot standing in a particular state \(s_t\).

It takes an action and then continues interacting with the environment.

Even if it takes exactly the same initial action, subsequent rewards can differ because:

1. The environment may be stochastic.
2. The policy may sample different subsequent actions.
3. Future transitions may lead to different states.

For example:

Same initial state and action, different future outcomes

Trajectory A  +100
Future rewards: +20, +30, +50

Trajectory B  -20
Future rewards: +10, -20, -10

Trajectory C +40
Future rewards: +10, +10, +20

Illustrative example, not experimental data.

The expected future reward might be approximately:

\[ Q(s_t,a_t) = \frac{100-20+40}{3} =40 \]

But a single sampled trajectory might give us 100, -20, or 40.

This creates a **high-variance** gradient estimator.

The key insight: We want to estimate **the expected quality of an action** rather than relying entirely on one sampled future.

**That is where value functions come in.**

If we collect many independent trajectories under the same conditions, the sample average converges to the expected value:
\[
\frac{1}{N}\sum_{i=1}^{N}\hat Q^{(i)}
\xrightarrow[N\to\infty]{}
Q^\pi(s,a)
\]

This is the law of large numbers.

**Why is this useful for policy gradients?**

Recall the REINFORCE estimator:
\[
\nabla_\theta J(\theta)
=\
\mathbb E
\left[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
G_t
\right]
\]

The sampled return \(G_t\) introduces variance into the gradient estimate.

If we could use the true \(Q^\pi(s_t,a_t)\), we would have:
\[
\nabla_\theta J(\theta)
=\
\mathbb E
\left[
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
Q^\pi(s_t,a_t)
\right]
\]

The expectation over future trajectories is now represented by the Q-function itself.

This **removes the randomness** associated with sampling future returns for a given state-action pair. It does not remove all gradient variance: **the state and action sampling still contribute variance.**

### Connection to Actor-Critic: why this matters

Now we can understand the central idea behind the critic.

REINFORCE:
\[
\underbrace{G_t}_{\text{sampled future return}}
\quad\longrightarrow\quad
\text{policy gradient}
\]

Actor-Critic:
\[
\underbrace{Q_\phi(s_t,a_t)}_{\text{learned expected return}}
\quad\longrightarrow\quad
\text{policy gradient}
\]

**The critic learns to approximate the expectation over future trajectories.**


This is one of the motivations for Actor-Critic: **learn a critic to approximate the expected return, rather than relying entirely on sampled returns.**

One important qualification: the true Q-function is **not automatically available** to us. Learning an approximation to it introduces its own estimation errors and trade-offs.


for example, a Q-critic is trained using a **Bellman target**:
\[
y_t=r_t+\gamma Q_{\text{target}}(s_{t+1},a_{t+1})
\]

where \(a_{t+1}\) is sampled from the current policy in an on-policy formulation.

The critic minimizes:
\[
L(\phi)
=\
\mathbb E
\left[
\left(
Q_\phi(s_t,a_t)-y_t
\right)^2
\right]
\]

This is how the critic gradually learns to predict expected future returns rather than memorizing one particular trajectory's return.

One more distinction: the critic's prediction is an approximation to the true expectation. It can have bias due to function approximation, imperfect training, and bootstrapping. So it is not automatically better in every respect than Monte Carlo returns.

**Key takeaways**
1. \(G_t\) is one sampled realization of future cumulative rewards.
2. \(Q^\pi(s,a)=\mathbb E[G_t\mid s_t=s,a_t=a]\) is the expected return.
3. The expectation generally includes randomness from policy, transitions, and rewards.
4. Some MDP formulations define the reward function as an expected reward, hiding the reward distribution inside \(r(s,a,s')\).
5. Actor-Critic learns a critic to approximate this expectation, reducing reliance on noisy sampled returns.

## 3. State value, action value, and advantage

There are three central quantities in Actor-Critic.

### 3.1 State-Action/Q value function:&#x20;\(Q^\pi(s,a)\)

Definition:

\[ Q^\pi(s_t,a_t) = \mathbb E_{\pi} \left[ \sum_{t'=t}^{H}r(s_{t'},a_{t'}) \mid s_t,a_t \right] \]

Interpretation:

> If I am currently in state \(s_t\), take action \(a_t\), and follow policy \(\pi\) afterward, how much cumulative reward should I expect?

Notice that we condition on both state and action.

The action is already selected. The expectation is over subsequent policy decisions and environment transitions.

### 3.2 State-value function:&#x20;\(V^\pi(s)\)

Definition:

\[ V^\pi(s_t) = \mathbb E_{a_t\sim\pi(\cdot|s_t)} \left[ Q^\pi(s_t,a_t) \right] \]

Interpretation:

> If I am in state \(s_t\) and follow policy \(\pi\), how much cumulative reward should I expect on average?

The difference is:

| Function         | Conditioning     | Meaning                                  |
| ---------------- | ---------------- | ---------------------------------------- |
| \(V^\pi(s)\)   | State            | Expected return from this state          |
| \(Q^\pi(s,a)\) | State and action | Expected return after taking this action |

This distinction is fundamental.

The value function evaluates the overall situation, while the Q-function evaluates a particular decision in that situation.

### 3.3 Advantage function:&#x20;\(A^\pi(s,a)\)

Definition:

\[ \boxed{ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) } \]

Interpretation:

> How much better or worse is taking action \(a\) compared with the average action under the current policy?

Consider:

\[ V^\pi(s)=50 \]

Different possible actions have the following values:

| Action    | Q-value | Advantage |
| --------- | ------- | --------- |
| \(a_1\) | 80      | +30       |
| \(a_2\) | 50      | 0         |
| \(a_3\) | 20      | -30       |

The interpretation:

- Positive advantage: action is better than average.
- Zero advantage: action is approximately average.
- Negative advantage: action is worse than average.

This gives us a much more useful learning signal.

Instead of asking whether an action produced a large reward, we ask whether it performed better than expected in that state.

## 4. Why does using an advantage function reduce variance?

The original policy-gradient estimator is:

\[ \nabla_\theta J(\theta) = \mathbb E \left[ \nabla_\theta\log\pi_\theta(a|s) Q^\pi(s,a) \right] \]

We can subtract a **state-dependent baseline**:

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E \left[ \nabla_\theta\log\pi_\theta(a|s) \left(Q^\pi(s,a)-V^\pi(s)\right) \right] } \]

where:
\[  A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \]

the better this estimate, the lower the variance

Therefore:

\[ \nabla_\theta J(\theta) = \mathbb E \left[ \nabla_\theta\log\pi_\theta(a|s) A^\pi(s,a) \right] \]

Why is this allowed?

### 4.1 Proving that subtracting a baseline is unbiased

The important property is that the baseline depends on the state, not the sampled action.

Consider the expected contribution from the baseline:

\[ \mathbb E_{a\sim\pi_\theta(\cdot|s)} \left[ \nabla_\theta\log\pi_\theta(a|s)b(s) \right] \]

Because \(b(s)\) is **independent of the action**, we can move it outside:

\[ = b(s) \mathbb E_a \left[ \nabla_\theta\log\pi_\theta(a|s) \right] \]

Using the log-derivative identity:

\[ \nabla_\theta\log\pi_\theta(a|s) = \frac{\nabla_\theta\pi_\theta(a|s)} {\pi_\theta(a|s)} \]

We obtain:

\[ = b(s) \sum_a \pi_\theta(a|s) \frac{\nabla_\theta\pi_\theta(a|s)} {\pi_\theta(a|s)} \]

\[ = b(s)\sum_a\nabla_\theta\pi_\theta(a|s) \]

\[ = b(s)\nabla_\theta \sum_a\pi_\theta(a|s) \]

Since probabilities sum to one:

\[ \sum_a\pi_\theta(a|s)=1 \]

Therefore:

\[ \boxed{ \mathbb E_a[ \nabla_\theta\log\pi_\theta(a|s)b(s) ]=0 } \]

**unbias**: This means subtracting a state-dependent baseline does not change the expected policy gradient.

It changes the variance, not the expected value.

The same reasoning applies to continuous action distributions, with the summation replaced by an integral.

### 4.2 Why does variance decrease?

Suppose the sampled return is:

\[ G_t=Q^\pi(s_t,a_t)+\epsilon \]

where \(\epsilon\) represents randomness from future trajectories.

Using the baseline, we get:

\[ G_t-V^\pi(s_t) \]

Instead of using an absolute return, we use a relative return.

If the state is already expected to produce a reward of 100, an observed return of 105 is not particularly impressive.

If the expected return is 20, an observed return of 105 is excellent.

The baseline removes part of the variation associated with the quality of the state itself.

Important distinction: An arbitrary **state-dependent baseline** preserves **unbiasedness**, even if it is imperfect. However, an inaccurate baseline may not reduce variance and can sometimes increase it. A good baseline is one that makes the gradient estimator less variable.

## 5. Three ways to estimate the policy gradient

The lecture presents three important approaches.

| Approach                        | Gradient multiplier       | Bias               | Variance    |
| ------------------------------- | ------------------------- | ------------------ | ----------- |
| REINFORCE                       | Monte Carlo return        | Unbiased           | High        |
| Actor-Critic with TD advantage  | \(r+\gamma V(s')-V(s)\) | Potentially biased | Lower       |
| Monte Carlo with value baseline | \(G_t-V(s_t)\)          | Unbiased           | Often lower |

The third approach is especially interesting.

We can use a learned value function as a baseline while retaining the Monte Carlo return as the learning signal.

This is important because:

- The Monte Carlo return provides an unbiased estimate of the action value.
- The learned state value provides a baseline.
- The resulting advantage estimate can have lower variance.

This distinction becomes important again in the GAE section.


# Part 2. Policy Evaluation

## 6. What is policy evaluation?

We now know that a value function can help improve policy gradients.

But where does the value function come from?

**We need to learn it.** This is the policy evaluation problem.

Given a policy \(\pi\), we want to estimate:

\[ V^\pi(s) = \mathbb E_\pi \left[ \sum_{t'=t}^{H}r(s_{t'},a_{t'}) \mid s_t=s \right] \]

\(V^\pi(s)\) tells us the expected cumulative future reward if we start from state \(s\) and follow policy \(\pi\).

In other words:

> Given a fixed policy, learn how much future reward we should expect from each state.

This is different from policy improvement.

- **Policy evaluation**: estimate how good the current policy is.
- **Policy improvement**: modify the policy to make it better.

Actor-Critic alternates between these two processes.

However, we generally **don't know the true value function**. We only have samples collected by interacting with the environment.

So we train a neural network to approximate it:
\[
\hat V_\phi(s)=f_\phi(s)
\]

Here:
- \(s\): input state.
- \(f_\phi\): neural network.
- \(\phi\): trainable parameters of the critic network (weights and biases).
- \(\hat V_\phi(s)\): network's predicted value.


**Why the hat?**

In mathematical notation, a hat often indicates an estimate or approximation of a quantity.
|Notation|	Meaning|
|---------|--------|
|\(V^\pi(s)\)	      |True value function of policy \(\pi\)
|\(\hat V_\phi(s)\)	|   Approximation learned by the critic
|\(\phi\)	          |  Critic's trainable parameters

The lecture's slide 16 explicitly depicts two separate neural networks: one representing \(\pi_\theta(a\mid s)\), parameterized by \(\theta\), and another representing \(\hat V^\pi_\phi(s)\), parameterized by \(\phi\).




## 7. Monte Carlo policy evaluation

The most direct solution is to run the policy and collect complete trajectories.

For every visited state \(s_t\), calculate the actual future reward:

\[ G_t= \sum_{t'=t}^{H}r(s_{t'},a_{t'}) \]

Then use these observations as supervised learning targets.

Suppose we have a neural network:

\[ \hat V_\phi^\pi(s) \]

Where:

- \(\phi\): critic network parameters.
- \(s\): state input.
- \(\hat V_\phi^\pi(s)\): predicted expected return.

We construct training data:

\[ \mathcal D= \left\{ (s_t^{(i)},G_t^{(i)}) \right\} \]

Then minimize the squared prediction error:

\[ \boxed{ \mathcal L(\phi) = \frac{1}{2} \sum_{i=1}^{N} \sum_{t=1}^{H} \left( \hat V_\phi^\pi(s_t^{(i)}) - G_t^{(i)} \right)^2 } \]

This is simply supervised regression.






### 7.1 Why does this work?

Consider a state \(s\) that appears in multiple trajectories.

| Trajectory | Observed return |
| ---------- | --------------- |
| 1          | 100             |
| 2          | 80              |
| 3          | 120             |
| 4          | 100             |

The optimal constant prediction under squared error is:

\[ \hat V(s)= \frac{100+80+120+100}{4} =100 \]

The neural network learns to approximate this conditional expected return across different states.

### 7.2 Limitations of Monte Carlo evaluation
  
Monte Carlo estimation has limitations:
1. It requires **complete trajectories**, which may be expensive. Must wait for the trajectory to finish.
2. Its targets can have **high variance** because they depend on all future rewards.
3. Difficult to use directly for continuing or very long-horizon tasks.
4. For long-horizon tasks, waiting until an episode ends can be inefficient.

Can we estimate returns without waiting for the entire episode?

This leads to bootstrapping.


## 8.  Temporal Difference learning(TD,bootstrapping) 

### **Bellman equations and Bootstrapping**

The fundamental idea is:

> Instead of observing the entire future reward sequence, estimate the immediate reward and use an existing value-function prediction for the remaining future.

Start with the **Bellman equation**:

\[ \boxed{ V^\pi(s) = \mathbb E_{a\sim\pi,s'\sim P} \left[ r(s,a)+\gamma V^\pi(s') \right] } \]

It is an exact identity for the true value function under the usual MDP and policy assumptions.

This means:

\[ \text{Expected total return} = \text{Immediate reward} + \text{Discounted future return} \]


But in practice, we use:
\[
V_\phi(s_t)
\approx
r_t+\gamma V_\phi(s_{t+1})
\]

This is an approximation because:
1. \(V_\phi\) is not necessarily the true value function.
2. We usually observe one sampled transition rather than the full expectation.
3. The neural network may not be able to represent the exact value function.

For the action-value function:

\[ Q^\pi(s,a) = \mathbb E \left[ r(s,a)+\gamma V^\pi(s') \mid s,a \right] \]



We can therefore construct a **training target**:

\[ \boxed{ y_t=r(s_t,a_t)+\gamma\hat V_\phi^\pi(s_{t+1}) } \]

The critic is trained using:

\[ \mathcal L(\phi) = \frac{1}{2} \left( \hat V_\phi^\pi(s_t)-y_t \right)^2 \]

The critic updates its parameters to make its prediction at \(s_t\) closer to \(y_t\)



----



**Why can We therefore construct a training target ?**

**The important insight:** We do not need to explicitly calculate every future reward if we already have an estimate of the value of the next state.

here is one problem: we don't know the true value function \(V^\pi\).

That's precisely why we train a critic neural network:
\[
\hat V_\phi^\pi(s)\approx V^\pi(s)
\]

Here:
- \(\phi\): critic network parameters.
- \(\hat V_\phi^\pi(s)\): critic's estimate of the state value.
- \(V^\pi(s)\): true expected return under policy \(\pi\).
We can substitute the critic's estimate for the unknown true next-state value:
\[
V^\pi(s_{t+1})
\approx
\hat V_\phi^\pi(s_{t+1})
\]

Then we obtain:
\[
\boxed{
y_t=r_t+\gamma\hat V_\phi^\pi(s_{t+1})
}
\]

This is the **one-step TD training target**.


Notice what happened:
- We observed only one actual reward: \(r(s,a)\).
- We did not wait for the entire episode to finish.
- We used the critic's prediction of the next state's future return.


The critic is using its own prediction to construct the target that it is trying to learn.

Isn't that circular?


This is a **bootstrapped target** because part of the target comes from the critic's own prediction.


**The central idea to remember:**

The Bellman equation gives us a recursive relationship between the value of the current state and the value of the next state. Since the true value function is unknown, we substitute the critic's current estimate for the next-state value and use the result as a supervised regression target.

That is why bootstrapping makes value-function learning possible without waiting for the entire future to unfold.

----

### Semi-gradient TD update

It is a form of bootstrapping, but there is an important implementation detail.

For the standard semi-gradient TD update, we treat the target as a constant during differentiation:
\[
\boxed{
\nabla_\phi\mathcal L
=\
(\hat V_\phi(s_t)-y_t)
\nabla_\phi\hat V_\phi(s_t)
}
\]

We do not propagate gradients through \(\hat V_\phi(s_{t+1})\) in the target.

In PyTorch:
```python
# Construct the TD target
with torch.no_grad():
    next_values = critic(next_states)
    targets = rewards + gamma * next_values

# Update the critic
current_values = critic(states)

critic_loss = 0.5 * (
    current_values - targets
).pow(2).mean()

critic_optimizer.zero_grad()
critic_loss.backward()
critic_optimizer.step()
```

This is called a **semi-gradient TD update**.

It is different from differentiating through both the current-state and next-state predictions.

This is a very important concept in reinforcement learning, and the name semi-gradient sounds more complicated than the underlying idea.

The easiest way to understand it is to compare two ways of calculating the gradient:
1. Full gradient: Differentiate through everything, including the critic's prediction inside the TD target.
2. Semi-gradient: Differentiate only through the current-state prediction, treating the TD target as a constant.
Why do we deliberately ignore part of the gradient? Let's derive it.

**1. Start with the TD learning objective**
Recall the one-step TD target:
\[
y_t=r_t+\gamma\hat V_\phi(s_{t+1})
\]

The critic tries to make its current-state prediction match this target:
\[
\mathcal L(\phi)
=\
\frac12
\left(
\hat V_\phi(s_t)-y_t
\right)^2
\]

Substitute the definition of \(y_t\):
\[
\boxed{
\mathcal L(\phi)=
\frac12
\left[
\hat V_\phi(s_t)
-r_t-\gamma\hat V_\phi(s_{t+1})
\right]^2
}
\]

Now look carefully.

Both predictions depend on the same parameters \(\phi\).
- \(\hat V_\phi(s_t)\): prediction for the current state.
- \(\hat V_\phi(s_{t+1})\): prediction for the next state.
They are produced by the same critic network.

This creates an interesting question:

When we calculate the gradient of the loss, should we differentiate through both predictions?


**2. Full gradient: Differentiate through both predictions**
Let's first calculate the ordinary mathematical gradient of the loss.

For convenience, define:
\[
e_t=
\hat V_\phi(s_t)
-r_t-\gamma\hat V_\phi(s_{t+1})
\]

Then:
\[
\mathcal L(\phi)=\frac12 e_t^2
\]

Using the chain rule:
\[
\nabla_\phi\mathcal L
=\
e_t\nabla_\phi e_t
\]

Now differentiate \(e_t\):
\[
\nabla_\phi e_t
=\
\nabla_\phi\hat V_\phi(s_t)-\gamma\nabla_\phi\hat V_\phi(s_{t+1})
\]

Therefore:
\[
\boxed{
\nabla_\phi\mathcal L
=\
e_t
\left[
\nabla_\phi\hat V_\phi(s_t) -
\gamma\nabla_\phi\hat V_\phi(s_{t+1})
\right]
}
\]

This is the full gradient.

Notice that it contains two terms:
| Term | 	Meaning |
|------| -------- |
|\(\nabla_\phi\hat V_\phi(s_t)\)	| How parameters affect the current-state prediction |
|\(-\gamma\nabla_\phi\hat V_\phi(s_{t+1})\)	| How parameters affect the next-state prediction inside the target |

So, full gradient descent changes the parameters in response to both predictions.


**3. Semi-gradient: Treat the target as a constant**
Now let's consider the semi-gradient approach.

Instead of differentiating through the target:
\[
y_t=r_t+\gamma\hat V_\phi(s_{t+1})
\]

we temporarily treat \(y_t\) as a fixed number when calculating the gradient.

Our loss is still:
\[
\mathcal L(\phi)=
\frac12
\left(
\hat V_\phi(s_t)-y_t
\right)^2
\]

But during differentiation, we assume:
\[
\nabla_\phi y_t=0
\]

Applying the chain rule:
\[
\boxed{
\nabla_\phi\mathcal L
=\
\left(\hat V_\phi(s_t)-y_t\right)
\nabla_\phi\hat V_\phi(s_t)
}
\]

This is the semi-gradient TD update.

**Why "semi"?**

Because we only calculate part of the full gradient. We differentiate through the current-state prediction, but not through the next-state prediction used in the target.


**4. A numerical example to understand the difference**
Let's simplify the critic to a single parameter:
\[
\hat V_\phi(s_t)=\phi
\]

\[
\hat V_\phi(s_{t+1})=2\phi
\]

Assume:
\[
r_t=1,\quad \gamma=0.9,\quad \phi=2
\]

The current prediction is:
\[
\hat V_\phi(s_t)=2
\]

The next-state prediction is:
\[
\hat V_\phi(s_{t+1})=4
\]

The TD target is:
\[
y_t=1+0.9(4)=4.6
\]

The error is:
\[
e_t=2-4.6=-2.6
\]

**A. Full gradient**

Our loss is:
\[
\mathcal L(\phi)
=\
\frac12(\phi-1-1.8\phi)^2
\]

Differentiate:
\[
\begin{aligned}
\frac{d\mathcal L}{d\phi}
&=(\phi-1-1.8\phi)(1-1.8)\\
&=(-2.6)(-0.8)\\
&=\boxed{2.08}
\end{aligned}
\]

**B. Semi-gradient**

Treat the target \(4.6\) as a constant:
\[
\mathcal L(\phi)=\frac12(\phi-4.6)^2
\]

Differentiate only the current prediction:
\[
\begin{aligned}
\frac{d\mathcal L}{d\phi}
&=(\phi-4.6)(1)\\
&=\boxed{-2.6}
\end{aligned}
\]

**Compare the gradients**
| Method	      |Gradient	 |Gradient descent direction |
| -------------|-----------|---------------------------|
| Full gradient	|\(+2.08\)| Decrease \(\phi\)          |
| Semi-gradient	|\(-2.6\)	 |Increase \(\phi\)          |

Different update directions!

This example is deliberately simple, but it demonstrates something important: differentiating through the target can fundamentally change the update.

The semi-gradient update says:
>Given my current estimate of the next state's value, adjust my current state's estimate toward the TD target.

It does not simultaneously try to change the next-state estimate to make the current TD error smaller.


**5. Why does reinforcement learning use semi-gradient TD?**
This is the conceptual heart of the topic.

Remember what the Bellman equation tells us:
\[
V^\pi(s_t)
=\
\mathbb E_\pi[
r_t+\gamma V^\pi(s_{t+1})
\mid s_t
]
\]

This is a **fixed-point equation**.

The value function is correct when its current-state prediction agrees with the expected immediate reward plus its next-state prediction.

We want the critic to find a function satisfying this relationship.

Semi-gradient TD treats the right-hand side as a target and adjusts the left-hand side toward it.

This is closely related to classical supervised learning:
- Input: \(s_t\)
- Prediction: \(\hat V_\phi(s_t)\)
- Target: \(y_t\)
- Loss: squared prediction error

There is an important distinction, though: unlike ordinary supervised learning, the target itself is generated using the current model.

Semi-gradient TD makes this moving target **temporarily fixed** during each update.

It is the standard approach in many value-based and Actor-Critic algorithms, including conventional TD(0) critic updates.


**6. How does torch.no_grad() implement semi-gradient TD?**
Now the code should make more sense.

```python
# 1. Construct the TD target
with torch.no_grad():
    next_values = critic(next_states)
    targets = rewards + gamma * next_values

# 2. Calculate current-state predictions
current_values = critic(states)

# 3. Calculate critic loss
critic_loss = 0.5 * (
    current_values - targets
).pow(2).mean()

# 4. Backpropagate and update
critic_optimizer.zero_grad()
critic_loss.backward()
critic_optimizer.step()
```


The critical part is:
```python
with torch.no_grad():    
  next_values = critic(next_states)    
  targets = rewards + gamma * next_values
```


torch.no_grad() tells PyTorch:
- Calculate the next-state values.
- Use them to construct the targets.
- Do not build a computation graph for these operations.
- Do not propagate gradients through these predictions.
Then:
current_values = critic(states)



This forward pass builds a computation graph, so gradients can flow through the current-state prediction.

Important: torch.no_grad() does not freeze the critic or prevent it from learning. It only disables gradient tracking for the target calculation. The critic still updates its shared parameters through current_values.

**7. Key takeaway: Three concepts you should distinguish**
| Concept	         |What happens? |
| -----------------|--------------|
| Bootstrapping	   |Use an existing value estimate to predict the remaining future return.
| Full gradient 	 |Differentiate through both the current prediction and the prediction inside the  target.
| Semi-gradient TD|Bootstrap the target, but stop gradients through that target.

The relationship is:
\[
\boxed{
\text{Bootstrapping} \neq \text{Semi-gradient}
}
\]

Bootstrapping describes **how we construct the target.**

Semi-gradient describes **how we calculate gradients when training against that target**.

They are related, but they are not the same concept.
A reasoning question
Suppose the critic predicts:
\[
\hat V(s_t)=5,\qquad
\hat V(s_{t+1})=10
\]

and:
\[
r_t=2,\qquad\gamma=0.9
\]

The TD target is 11.

During a semi-gradient update, which prediction are we trying to move toward 11?

A. Both \(\hat V(s_t)\) and \(\hat V(s_{t+1})\).

B. Only \(\hat V(s_t)\), treating the next-state prediction as a fixed target for this update.

The correct answer is B. Understanding why is the key to understanding semi-gradient TD.

----

### Monte Carlo vs. Temporal Difference learning

**Mental model:**
- Monte Carlo: "I'll wait until the journey finishes, then calculate how much reward I actually accumulated."
- Temporal Difference: "I'll observe the next step, use what I currently believe about the future, and update my estimate immediately."

The second approach is possible because Bellman equations express a long-term expected return as a recursive relationship between the current state and the next state.

That is why Bellman equations are so central to RL: they turn long-horizon return estimation into a sequence of local learning updates.



**Monte Carlo target**

\[ G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots \]


Advantages:
- Uses actual future observed rewards throughout the trajectory.
- No value-function bootstrap is needed. Does not bootstrap from the critic's future-state prediction.


Disadvantages:
- Must wait for the trajectory to finish.
- Can have high variance.
- Difficult to use directly for continuing or very long-horizon tasks.

----

**One-step Temporal-Difference (TD)  target**

\[ y_t=r_t+\gamma\hat V(s_{t+1}) \]

Uses immediate reward and an estimated future value.

Advantages:
- Can update after every transition.
- Usually lower variance.
- Does not require waiting for the episode to finish.


Disadvantages:
- Depends on the accuracy of the critic's prediction.
- Can introduce bias when the critic is inaccurate.



| Property                  | Monte Carlo               | One-step TD                     |
| ------------------------- | ------------------------- | ------------------------------- |
| Target                    | Complete observed return, Actual cumulative rewards | One-step reward + estimated next value |
|Target equation|  \(G_t=\sum_{k=t}^T\gamma^{k-t}r_k\)| \(r_t+\gamma V_\phi(s_{t+1})\)|
| Complete episode required | Usually yes               | No                              |
| Requires episode termination? |	Usually yes	          |  No  |
| Actual rewards used       | Entire future trajectory  | One immediate reward            |
| Learning timing            | After collecting returns/episode  | After each transition, Can update every transition     |
| Bootstrapping             | No                        | Yes                             |
| Variance                  | Generally Higher          | Usually lower                   |
| Bias                      | Unbiased return target under policy sampling   | Target can be biased by value approximation, Depends on critic accuracy      |


This is the classic bias-variance trade-off in reinforcement learning.

**Monte Carlo targets** are unbiased for the expected return under the sampled policy, but have high variance.

**Temporal-Difference (TD)  targets** are usually lower variance, but introduce bias when the critic is inaccurate.

## 9. Discount factor&#x20;\(\gamma\)

What happens if the task has an infinite horizon?

Without discounting, the cumulative reward could become unbounded.

The lecture introduces:

\[ \boxed{ G_t= \sum_{k=0}^{\infty}\gamma^k r_{t+k} } \]

Where:

\[ 0\leq\gamma\leq1 \]

Interpretation:

- \(\gamma=0\): only immediate reward matters.
- \(\gamma\approx1\): future rewards matter almost as much as immediate rewards.
- Smaller \(\gamma\): stronger preference for immediate rewards.

For example, if \(\gamma=0.99\):

\[ G_t= r_t+0.99r_{t+1}+0.99^2r_{t+2}+\cdots \]

The lecture mentions 0.99 as a practical example.

### 9.1 Does discounting change the MDP?

**1. Start with the original discounted return**
In a standard MDP, the discounted return is:
\[
G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k}
\]

where:
- \(r_{t+k}\): reward received \(k\) steps into the future.
- \(\gamma\in[0,1)\): discount factor.
- \(\gamma^k\): weight assigned to that future reward.
For example, suppose:
\[
\gamma=0.9
\]

And the agent receives a reward of 10 at every timestep.

The discounted return is:
\[
G=10+0.9(10)+0.9^2(10)+0.9^3(10)+\cdots
\]

\[
=10+9+8.1+7.29+\cdots
\]

The important question is:

Why do we multiply future rewards by \(0.9, 0.9^2, 0.9^3,\ldots\)?



This provides an alternative interpretation of discounted returns: future rewards are weighted by the probability that the process continues.

The lecture gives an alternative interpretation.

**2. Construct a modified MDP with random termination**


An interesting point on page 12 is that discounting can be interpreted as modifying the transition structure.

The lecture illustrates this by adding a termination transition with probability \(1-\gamma\) that you enter that state and recevie no reward forever. while retaining the original transition with probability \(\gamma\).

Imagine modifying the original MDP.
At every timestep, instead of always following the original transition dynamics, we introduce a random decision:
- With probability \(\gamma\), continue the original MDP.
- With probability \(1-\gamma\), transition to a new terminal state.
The terminal state is absorbing: once the agent enters it, it receives zero reward forever.

The modified transition probability is:
\[
\boxed{
\tilde P(s'\mid s,a)=\gamma P(s'\mid s,a)
}
\]

for original nonterminal states \(s'\).

And:
\[
\boxed{
\tilde P(s_{\text{terminal}}\mid s,a)=1-\gamma
}
\]

This is exactly what the diagram on page 12 illustrates. The original transitions are retained, but their probabilities are scaled by \(\gamma\), and a new transition to the terminal state is introduced with probability \(1-\gamma\).

Notice that we have not changed the original transition probabilities conditional on continuing. We have added another possibility: termination.


**so this discount estimator is just expeted reward in this modified MDP.**

**3. Why does this produce the same result as discounting?**

This is the central mathematical derivation.

Suppose the agent starts at timestep 0.

Let \(C_k\) be an indicator variable:
\[
C_k=
\begin{cases}
1 & \text{if the agent survives until timestep }k\\
0 & \text{otherwise}
\end{cases}
\]

The probability of surviving one step is \(\gamma\).

The probability of surviving two consecutive steps is:
\[
P(C_2=1)=\gamma\times\gamma=\gamma^2
\]

Similarly:
\[
P(C_k=1)=\gamma^k
\]

Now consider the return in the modified MDP.

Since the agent only receives the reward at timestep \(k\) if it survives until that timestep:
\[
\tilde G=\sum_{k=0}^{\infty}C_k r_k
\]

Take the expectation:
\[
\mathbb E[\tilde G]
=\
\mathbb E\left[\sum_{k=0}^{\infty}C_k r_k\right]
\]

Using linearity of expectation:
\[
=\
\sum_{k=0}^{\infty}\mathbb E[C_k r_k]
\]

Assuming the termination decisions are independent of the original MDP's trajectory:
\[
=\
\sum_{k=0}^{\infty}
P(C_k=1)\mathbb E[r_k]
\]

Substitute the survival probability:
\[
=\
\sum_{k=0}^{\infty}
\gamma^k\mathbb E[r_k]
\]

Therefore:
\[
\boxed{
\mathbb E[\tilde G]
=\
\mathbb E\left[
\sum_{k=0}^{\infty}\gamma^k r_k
\right]
}
\]

This is the mathematical equivalence.

The expected undiscounted return in the modified MDP is equal to the expected discounted return in the original MDP.
Core equivalence
\[
\boxed{
V_{\text{modified MDP}}^\pi(s)
=\
V_{\text{discounted original MDP}}^\pi(s)
}
\]


4. A numerical example
Let's make the interpretation concrete.

Suppose:
- \(\gamma=0.9\).
- The agent receives 10 at every timestep.
- The original MDP never terminates.
In the original MDP:

| Timestep | Reward | Discount factor | Discounted reward |
| -------- | ------ | --------------- | ----------------- |
| 0        | 10     | 1.000           | 10                |
| 1        | 10     | 0.900           | 9                 |
| 2        | 10     | 0.810           | 8.1               |
| 3        | 10     | 0.729           | 7.29              |
| 4        | 10     | 0.6561          | 6.561             |

The discounted return is:
\[
G=10+9+8.1+7.29+\cdots=100
\]

Now consider the modified MDP.

Imagine running it 10,000 times.
| Timestep | Probability of surviving until this timestep | Expected reward contribution |
| -------- | -------------------------------------------- | ---------------------------- |
| 0        | 1.000                                        | 10                           |
| 1        | 0.900                                        | 9                            |
| 2        | 0.810                                        | 8.1                          |
| 3        | 0.729                                        | 7.29                         |
| 4        | 0.6561                                       | 6.561  

The expected total reward is also:
\[
\mathbb E[\tilde G]=100
\]

Why?

Because the reward at timestep 3, for example, is received in only 72.9% of the simulated episodes. Its expected contribution is:
\[
0.729\times10=7.29
\]

That is exactly the discounted reward in the original MDP.

**5. Does discounting actually change the MDP?**
Here we need to distinguish two interpretations.

| Perspective               | What happens?                                                                                     |
| ------------------------- | ------------------------------------------------------------------------------------------------- |
| Original discounted MDP   | The environment remains unchanged, but future rewards are multiplied by \(\gamma^k\).           |
| Modified undiscounted MDP | The transition dynamics are changed by adding a random termination probability of \(1-\gamma\). |
They are mathematically equivalent in terms of expected return, but they describe different ways of constructing the problem.

This is an important distinction: we do not have to physically change the environment to use discounting. The modified MDP is an alternative mathematical interpretation.


**6. Why is this interpretation useful?**
It provides a useful way to understand why discounting is used in RL.

**First: It gives future rewards a natural interpretation.**

Instead of saying:
A reward received 10 steps later is worth less because we arbitrarily assign it a smaller weight.

We can say:
There is a probability that the process will terminate before that reward is received.

**Second: It connects discounted and undiscounted objectives.**

We can study a discounted infinite-horizon problem as an equivalent undiscounted problem with random termination.

**Third: It helps explain the mathematical properties of discounted value functions.**

For bounded rewards and \(\gamma<1\), the infinite discounted sum is bounded:
\[
|G_t|
\leq
\sum_{k=0}^{\infty}\gamma^k R_{\max}
=\
\frac{R_{\max}}{1-\gamma}
\]

The random-termination interpretation gives an intuitive explanation for why the effective horizon is finite, even when the original environment can continue forever.

**7. One important connection: discount factor and effective horizon**
If \(\gamma=0.9\), the probability of surviving 10 steps is:
\[
0.9^{10}\approx0.349
\]

If \(\gamma=0.99\):
\[
0.99^{10}\approx0.904
\]

So a larger discount factor means a lower probability of terminating at each step and a longer effective horizon.

A common rough approximation is:
\[
\boxed{H_{\text{effective}}\approx\frac{1}{1-\gamma}}
\]

| Discount factor | Approximate effective horizon |
| --------------- | ----------------------------- |
| 0.90            | 10 steps                      |
| 0.95            | 20 steps                      |
| 0.99            | 100 steps                     |
| 0.999           | 1,000 steps                   |

This is an approximation, not a hard episode-length limit.


**Key takeaway**
When the lecture says:
"So this discount estimator is just expected reward in this modified MDP."

It means:
1. Start with the original MDP.
2. Add a probability \(1-\gamma\) of terminating at every timestep.
3. Keep the original transition dynamics with probability \(\gamma\).
4. Give zero reward after termination.
5. Calculate the ordinary, undiscounted expected return in this modified MDP.
The probability of surviving until timestep \(k\) is \(\gamma^k\), so the expected contribution of reward \(r_k\) is exactly \(\gamma^k\mathbb E[r_k]\).

My recommendation: Remember this as the survival probability interpretation of discounting. It is especially useful when studying infinite-horizon MDPs, Bellman equations, and the distinction between episodic and continuing tasks.


## 10. Time-varying vs. time-invariant value functions


Initially, we can write the critic as:

\[ \hat V_\phi(s_t) \]

The training data consists of:

\[ (s_t,r_t+\gamma\hat V_\phi(s_{t+1})) \]

However, if the environment's dynamics and reward structure are stationary, we often do not need to distinguish between different timestep indices.

We can represent each transition as:

\[ (s_i,a_i,s_i') \]

and train on:

\[ \left( s_i,\, r(s_i,a_i)+\gamma\hat V_\phi(s_i') \right) \]

This is a notational simplification: we have not changed the underlying learning problem.

### Policy evaluation Historical examples



- TD-Gammon (Gerald Tesauro, 1992).
- AlphaGo (Silver et al., 2016).

In both cases, the value network estimates the expected game outcome given the current board state.

The game outcome becomes the reward, and the board position becomes the state.

This demonstrates that value-function learning is useful even when rewards are sparse and only become available at the end of a game.

lec-6[1].pdf

# Part 3. A Basic Actor-Critic Algorithm

## 11. What is Actor-Critic?

We now have two components:

1. A policy that chooses actions.
2. A value function that evaluates states.

Combining them gives us Actor-Critic.

### Actor-Critic architecture

- **Actor** | \(\pi_\theta(a|s)\) | Policy network | Decides what action to take | 
- **Critic** | \(\hat V_\phi(s)\)  | Value network  |  Evaluates how good the state is |

- **Advantage estimation** | \( \hat A(s,a) = r+\gamma\hat V(s')-\hat V(s) \) | The critic provides the learning signal used to update the actor.

The actor and critic have different objectives:

| Component | Objective                           | Parameters   |
| --------- | ----------------------------------- | ------------ |
| Actor     | Maximize expected cumulative reward | \(\theta\) |
| Critic    | Minimize value prediction error     | \(\phi\)   |

They are trained together, but their losses are different.

## 12. Deriving the basic Actor-Critic algorithm

Start with the Bellman equation:

\[ Q^\pi(s_t,a_t) = r(s_t,a_t)+ \gamma\mathbb E[V^\pi(s_{t+1})] \]

We can approximate the action value using the critic:

\[ \hat Q(s_t,a_t) = r(s_t,a_t)+ \gamma\hat V_\phi(s_{t+1}) \]

Now subtract the current state value:

\[ \boxed{ \hat A(s_t,a_t) = r(s_t,a_t) +\gamma\hat V_\phi(s_{t+1}) -\hat V_\phi(s_t) } \]

This is the **one-step TD advantage estimate**.

It is also called the **one-step TD error** in this context.

Let's understand the intuition.

Suppose:

\[ \hat V(s_t)=50 \]

\[ r_t=10 \]

\[ \gamma=0.99 \]

\[ \hat V(s_{t+1})=60 \]

Then:

\[ \hat A_t = 10+0.99(60)-50 \]

\[ \boxed{\hat A_t=19.4} \]

The action produced a better-than-expected outcome.

The actor should increase the probability of taking this action in a similar state.

If the advantage were negative, the actor would decrease its probability.


So the same TD error has two roles:
- **Critic**: measures the error between the current value prediction and its bootstrapped target.
- **Actor**: estimates whether the sampled action performed better or worse than expected, and uses that information to improve the policy.


GAE extends this idea by combining multiple future TD errors:
\[
\hat A_t^{GAE}
=\
\delta_t+\gamma\lambda\delta_{t+1}
+(\gamma\lambda)^2\delta_{t+2}+\cdots
\]


## 13. Batch Actor-Critic

Algorithm: **Batch Actor-Critic**

Inputs:

- Actor \(\pi_\theta(a|s)\) : learns which actions to take.
- Critic \(\hat V_\phi(s)\) : learns how good a state is under the current policy.
- Discount factor \(\gamma\).
- Learning rates \(\alpha_\theta,\alpha_\phi\).

The most important idea is that the critic does not directly tell the actor which action to choose. Instead, it evaluates the actor's decisions, and that evaluation is used to improve the actor through policy gradients.

Procedure:

1\. Collect transitions using the current policy, sample \(\{(s_i,a_i,s_i')\}\) from \(\pi_\theta(a|s)\)

\[ \mathcal D= \{(s_i,a_i,s_i')\}_{i=1}^{B} \]

2\. Calculate bootstrapped targets:

\[ \boxed{ y_i=r(s_i,a_i)+\gamma\hat V_\phi(s_i') } \]

3\. refit \(\hat V_\phi(s_i)\) to targets \({y_i}\),update the critic using regression:

\[ \boxed{ \mathcal L_V(\phi) = \frac{1}{2B} \sum_{i=1}^{B} (\hat V_\phi(s_i)-y_i)^2 } \]

4\. Calculate advantages:

\[ \boxed{ \hat A_i= r(s_i,a_i)+ \gamma\hat V_\phi(s_i') -\hat V_\phi(s_i) } \]

5\. Calculate the policy gradient:

\[ \boxed{ \hat g_\theta = \frac{1}{B} \sum_{i=1}^{B} \nabla_\theta\log\pi_\theta(a_i|s_i) \hat A_i } \]

6\. Update actor parameters:

\[ \theta\leftarrow\theta+\alpha_\theta\hat g_\theta \]

Notice that the critic uses **gradient descent** to minimize its loss, while the actor uses **gradient ascent** to maximize the policy objective.

### 13.1 Why are there two neural networks?

The actor and critic approximate two different functions.

\[ \pi_\theta(a|s) \qquad\text{and}\qquad V_\phi(s) \]

They can have independent network architectures and parameter sets.

For example:

```python
actor = ActorNetwork(state_dim, action_dim)
critic = CriticNetwork(state_dim)
```

The actor produces an action distribution. The critic produces a scalar value prediction.

The lecture illustrates them as two separate neural networks on page 16.


### 13.2 How to train the critic neural network ?
#### What does the critic neural network look like?
At a high level, it is a function approximator that maps a state to a single scalar.
Critic network: state → estimated value
- Input state \(s\) : e.g. robot position, velocity, environment features
- Hidden layers : Linear layers + ReLU / other activations
- Output: one scalar \(\hat V_\phi(s)\), Predicted expected future return

For example, suppose the state is a vector:
\[
s=
\begin{bmatrix}
x\\
v\\
\theta\\
\dot\theta
\end{bmatrix}
\]

These could represent the position, velocity, angle, and angular velocity of a CartPole system.

The critic might be a multilayer perceptron:
\[
h_1=\operatorname{ReLU}(W_1s+b_1)
\]

\[
h_2=\operatorname{ReLU}(W_2h_1+b_2)
\]

\[
\boxed{\hat V_\phi(s)=W_3h_2+b_3}
\]

Notice that the final layer outputs just one number, not a probability distribution.

For example:
\[
\hat V_\phi(s)=12.5
\]

This means the critic estimates that following the current policy from this state will produce an expected discounted return of 12.5.

The exact architecture is a design choice. The lecture illustrates neural networks but does not prescribe a particular number of layers or hidden units.


#### How do we calculate \(\hat V_\phi(s)\) using the neural network?
There are two stages:
- Forward pass: use the network to predict a value.
- Training: compare the prediction with a target and update network parameters.
  
**Step 1: Forward pass**
Suppose we collect one transition:
\[
(s_i,a_i,r_i,s_i')
\]

We feed the current state \(s_i\) into the critic:
\[
\hat V_\phi(s_i)=f_\phi(s_i)
\]

We also feed the next state into the same network:
\[
\hat V_\phi(s_i')=f_\phi(s_i')
\]

The network parameters \(\phi\) are shared. We are simply evaluating two different inputs.

**Step 2: Calculate the target**
The lecture uses a one-step TD target:
\[
\boxed{
y_i=r_i+\gamma\hat V_\phi(s_i')
}
\]

For example, suppose:
\[
r_i=2,\quad \gamma=0.9,\quad
\hat V_\phi(s_i')=10
\]

Then:
\[
y_i=2+0.9(10)=11
\]

Interpretation:
- The agent received an immediate reward of 2.
- The critic estimates that the next state is worth 10.
- Therefore, the current state should be worth approximately 11.

**Step 3: Calculate the critic loss**
Suppose the critic currently predicts:
\[
\hat V_\phi(s_i)=8
\]

But the target is 11.

The prediction error is:
\[
8-11=-3
\]

The squared-error loss is:
\[
L_V(\phi)=\frac12(8-11)^2=4.5
\]

We then update the critic parameters using gradient descent:
\[
\boxed{
\phi\leftarrow\phi-\alpha_\phi\nabla_\phi L_V(\phi)
}
\]

This changes the network weights so that its prediction moves closer to the target.

In an implementation, the TD target is normally treated as a constant during this critic update (detach() in PyTorch). Otherwise, gradients would also flow through the target network evaluation, which is not the standard semi-gradient TD update.


### 13.3 how do we calculate the policy gradient?


Your question about step 5 is particularly important because it involves two different neural networks and two different sets of parameters.

Recall:
\[
\boxed{
\hat g_\theta=
\frac1B\sum_{i=1}^{B}
\nabla_\theta\log\pi_\theta(a_i\mid s_i)
\hat A_i
}
\]

Let's understand each component.

**Step 1: The actor neural network**
Unlike the critic, the actor outputs a probability distribution over actions.

For a discrete action space, suppose we have three possible actions:
- Left
- Stay
- Right

The actor takes state \(s\) as input and produces three logits:
\[
z_\theta(s)=
\begin{bmatrix}
z_1\\z_2\\z_3
\end{bmatrix}
\]

We apply softmax:
\[
\pi_\theta(a\mid s)=\operatorname{softmax}(z_\theta(s))
\]

For example:
\[
\pi_\theta(\cdot\mid s)=
\begin{bmatrix}
0.2\\
0.5\\
0.3
\end{bmatrix}
\]

This means:

| Action | Probability |
| ------ | ----------- |
| Left   | 0.2         |
| Stay   | 0.5         |
| Right  | 0.3         |


The actor samples an action from this distribution.

Suppose it samples Right:
\[
a_i=\text{Right}
\]

Then:
\[
\log\pi_\theta(a_i\mid s_i)=\log(0.3)
\]

**Step 2: Calculate the advantage**
The advantage is:
\[
\hat A_i=
r_i+\gamma\hat V_\phi(s_i')-\hat V_\phi(s_i)
\]

Using our earlier example, suppose:
\[
r_i=2
\]

\[
\gamma=0.9
\]

\[
\hat V_\phi(s_i')=10
\]

\[
\hat V_\phi(s_i)=8
\]

Then:
\[
\hat A_i=2+0.9(10)-8=3
\]

**What does this mean?**

The critic estimates that the actual outcome of taking this action was better than the expected value of the starting state by 3.

So this action was better than expected.

**Step 3: Calculate the gradient of log probability**
Now comes the key operation:
\[
\nabla_\theta\log\pi_\theta(a_i\mid s_i)
\]

This means:
Calculate how the log probability of selecting this particular action changes with respect to the actor's parameters.

Notice that we differentiate with respect to \(\theta\), not \(\phi\).

The critic parameters are not updated by this operation.

For our example:
\[
\hat A_i=3
\]

Therefore, the policy gradient contribution is:
\[
g_i=
3\nabla_\theta\log\pi_\theta(\text{Right}\mid s_i)
\]

Since the advantage is positive, gradient ascent will increase the probability of selecting Right in this state (locally, assuming a standard differentiable policy).

What if the advantage were negative?

For example:
\[
\hat A_i=-2
\]

Then:
\[
g_i=
-2\nabla_\theta\log\pi_\theta(\text{Right}\mid s_i)
\]

Gradient ascent would push the actor in the opposite direction, decreasing the probability of selecting Right.

This gives us a useful intuition:
How advantage influences the actor
- Positive advantage | Increase | Increase the probability of this action
- Negative advantage | Decrease | Decrease the probability of this action
- Zero advantage     | No update contribution | This sample contributes zero policy gradient



**Step 4: Average the gradients over the batch**

Suppose we collect three transitions:
| Sample | Action | Advantage | Interpretation       |
| ------ | ------ | --------- | -------------------- |
| 1      | Right  | +3        | Increase probability |
| 2      | Left   | -2        | Decrease probability |
| 3      | Stay   | +1        | Increase probability |


For each sample, calculate:
\[
g_i=
\nabla_\theta\log\pi_\theta(a_i\mid s_i)\hat A_i
\]

Then average:
\[
\hat g_\theta=\frac13(g_1+g_2+g_3)
\]

This is a vector because \(\theta\) contains all the actor network's parameters.

Finally, perform gradient ascent:
\[
\boxed{
\theta\leftarrow\theta+\alpha_\theta\hat g_\theta
}
\]

The actor's weights are updated to improve the policy.

#### How would we implement this in PyTorch?

Here is a minimal implementation for a discrete-action environment.

We assume:

- `actor` is a neural network that outputs action logits.
- `critic` is a neural network that outputs one value per state.
- `states`, `actions`, `rewards`, and `next_states` are collected from the current policy.

**Actor and critic architectures**

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, states):
        return self.net(states)  # logits


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, states):
        return self.net(states).squeeze(-1)
```

**Training step**

```python
actor = Actor(state_dim, action_dim)
critic = Critic(state_dim)

actor_optimizer = torch.optim.Adam(
    actor.parameters(), lr=3e-4
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(), lr=1e-3
)

# states:      [B, state_dim]
# actions:     [B]
# rewards:     [B]
# next_states: [B, state_dim]

gamma = 0.99

# ---------------------------------
# 1. Critic update
# ---------------------------------

with torch.no_grad():
    next_values = critic(next_states)

    targets = rewards + gamma * next_values

values = critic(states)

critic_loss = 0.5 * (
    (values - targets) ** 2
).mean()

critic_optimizer.zero_grad()
critic_loss.backward()
critic_optimizer.step()


# ---------------------------------
# 2. Calculate advantages
# ---------------------------------

with torch.no_grad():
    current_values = critic(states)
    next_values = critic(next_states)

    advantages = (
        rewards + gamma * next_values - current_values
    )


# ---------------------------------
# 3. Actor update
# ---------------------------------

logits = actor(states)

log_probs = F.log_softmax(logits, dim=-1)

selected_log_probs = log_probs.gather(
    dim=1,
    index=actions.unsqueeze(1)
).squeeze(1)

actor_loss = -(
    selected_log_probs * advantages
).mean()

actor_optimizer.zero_grad()
actor_loss.backward()
actor_optimizer.step()
```

There is one implementation detail worth noticing:

```python
actor_loss = -(    selected_log_probs * advantages).mean()
```

We use a negative sign because PyTorch optimizers perform gradient descent, while policy optimization requires gradient ascent.

Minimizing:

\[
L_{\text{actor}}(\theta)
=
-\frac1B\sum_i
\log\pi_\theta(a_i\mid s_i)\hat A_i
\]

is equivalent to maximizing the policy-gradient objective.

### The complete Actor-Critic data flow
Let's put everything together.
- Environment : Produces states, rewards and transitions
- Actor network \(\pi_\theta(a\mid s)\) : Samples actions
- Collected batch : \((s_i,a_i,r_i,s_i')\)
- Critic: Estimate state values \(\hat V_\phi(s)\) | TD target and regression loss | Update \(\phi\)
- Actor : Estimate action probabilities \(\pi_\theta(a\mid s)\) | Log probability × advantage |Update \(\theta\)




The critic supplies the advantage signal used by the actor. The two networks have separate parameters and optimizers.

**Three important points to remember**
| Question                                   | Answer                                                                                                                |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| Why does the critic output one scalar?     | It estimates the expected future return from a state.                                                                 |
| Why does the actor output probabilities?   | It represents a policy from which actions can be sampled.                                                             |
| Why multiply log probability by advantage? | It reinforces actions that performed better than expected and discourages actions that performed worse than expected. |

One subtle but important distinction: the critic estimates \(V^\pi(s)\), not the value of a particular action. That is why the algorithm uses the TD error:
\[
\hat A(s,a)=r+\gamma\hat V(s')-\hat V(s)
\]

to evaluate whether the selected action was better or worse than the state-value baseline.

This is also why the method is called Actor-Critic: the actor learns the policy, while the critic evaluates it.

A useful next conceptual step: Understand why the actor gradient uses \(\nabla_\theta\log\pi_\theta(a\mid s)\), rather than directly differentiating the critic's output with respect to the actor's parameters. That distinction leads naturally to the difference between policy-gradient Actor-Critic and deterministic policy-gradient methods such as DDPG.

## 14. Online Actor-Critic

Batch Actor-Critic collects multiple transitions before updating the networks.

But what if we only have one transition?

The lecture introduces online Actor-Critic on pages 17–18.

Instead of waiting for a complete batch:

1. Take one action: \(a_i \)
2. Observe the next state and reward: \((s_i,a_i,s_i')\)
3. Calculate the TD target: \(y_i=r_i+\gamma\hat V_\phi(s_i')\)
4. Update the critic.
  - The critic loss for one transition is:

\[ \mathcal L_i(\phi) = \frac12 \left( \hat V_\phi(s_i)-y_i \right)^2 \]
  - The critic update is:

\[ \phi\leftarrow \phi-\alpha_\phi\nabla_\phi\mathcal L_i(\phi) \]


5. Calculate the advantage.

\[ \hat A_i= r_i+\gamma\hat V_\phi(s_i')-\hat V_\phi(s_i) \]

6. Update the actor.
-  the policy gradient
\[\nabla_\theta J(\theta) = \nabla_\theta\log\pi_\theta(a_i|s_i) \hat A_i\]
-  update the model of actor
\[ \theta\leftarrow \theta+ \alpha_\theta \nabla_\theta\log\pi_\theta(a_i|s_i) \hat A_i \]

### 14.1 What is A3C(Asynchronous Advantage Actor-Critic)?

The lecture introduces A3C as an example of online Actor-Critic.


The important practical observation in the lecture is that online Actor-Critic often works better with multiple parallel workers.

Conceptually:

Parallel environment workers

- Worker 1: Collect transitions
- Worker 2: Collect transitions
- Worker 3: Collect transitions
- Shared learning process : Aggregate experience and update policy/value estimates

Parallel workers provide more diverse experience and can improve training throughput.

One historical detail: A3C was introduced in the 2016 paper *Asynchronous Methods for Deep Reinforcement Learning*.

The lecture uses it to illustrate the transition from basic Actor-Critic to practical implementations.

# Part 4. On-Policy Actor-Critic and Generalized Advantage Estimation

## 15. Why is basic Actor-Critic not enough?

We now have a basic algorithm, but there is still an important problem.

**Policy gradient: the Monte Carlo With a baseline**
we use the reward-to-go:




\[ \boxed{ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)}) (\hat Q_t^{(i)}-b_t) } \]
where:
\[  \hat Q_t = \sum_{t'=t}^{H}r(s_{t'},a_{t'})  \]

**the Monte Carlo advantage:**
\[
\boxed{
\hat A_{MC}(s_t,a_t)
=\
\sum_{t'=t}^{H}\gamma^{t'-t} r{(s_t',a_t')}
-\hat V^\pi_\phi(s_t)
}
\]
This does not bootstrap from the next state's estimated value.

But it depends on the entire sampled future, so it has higher variance.



**Actor-Critic**:

\[ \boxed{ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})  \hat A_{TD}(s_t,a_t) } \]

**The one-step TD advantage:**
\[ \boxed{ \hat A_{TD}(s_t,a_t) = r_t(s_t,a_t)+\gamma\hat V^\pi_\phi(s_{t+1})-\hat V^\pi_\phi(s_t) } \]

- This estimate is computationally efficient 
- lower variance (due to critic)
- not unbiased (if the critic is not perfect). it depends on the critic's accuracy. If the critic predicts the next state's value incorrectly, the advantage estimate will also be incorrect. This introduces bias.


> Can we combine TD estimation \(V^\pi_\phi\) and keep the estimator unbiased? to control the bias-variance trade-off?

The answer is GAE.



## 16. Understanding n-step returns

Before GAE, we need to understand n-step returns.

### 16.1 One-step return

\[ \hat A_1(s_t,a_t) = r_t+\gamma\hat V(s_{t+1})-\hat V(s_t) \]

We observe one reward and bootstrap at the next state.

### 16.2 Two-step return

\[ \hat A_2(s_t,a_t) = r_t+\gamma r_{t+1} +\gamma^2\hat V(s_{t+2}) -\hat V(s_t) \]

We observe two actual rewards and bootstrap after two steps.

### 16.3 Three-step return

\[ \hat A_3(s_t,a_t) = r_t+\gamma r_{t+1} +\gamma^2r_{t+2} +\gamma^3\hat V(s_{t+3}) -\hat V(s_t) \]

We observe three actual rewards and bootstrap after three steps.

### 16.4 General n-step return

\[ \boxed{ \hat A_n(s_t,a_t) = \sum_{k=0}^{n-1}\gamma^k r_{t+k} + \gamma^n\hat V(s_{t+n}) - \hat V(s_t) } \]

As \(n\) increases:

- We rely more on actual sampled rewards.
- We rely less on the critic's predictions.
- The estimator's bias generally decreases.
- The estimator's variance generally increases.

| Estimator   | Actual rewards | Bootstrap         | Typical behavior                        |
| ----------- | -------------- | ----------------- | --------------------------------------- |
| 1-step      | 1              | \(V(s_{t+1})\) | Lower variance, more critic bias        |
| 2-step      | 2              | \(V(s_{t+2})\) | Intermediate                            |
| 5-step      | 5              | \(V(s_{t+5})\) | More actual reward information          |
| Monte Carlo | Entire future  | None              | Unbiased return target, higher variance |

The lecture suggests that choosing \(n>1\) often works better than using only one step.

## 17. Generalized Advantage Estimation (GAE)

This is one of the most important concepts in Lecture 6.

Instead of choosing one particular \(n\), why not combine all possible n-step estimates?

The lecture defines:

\[ \boxed{ \hat A_{GAE}(s_t,a_t) = \sum_{n=1}^{\infty}w_n\hat A_n(s_t,a_t) } \]

Where:

\[ w_n\propto\lambda^{n-1} \]

The weights decay exponentially.

This means shorter-horizon estimates receive more weight when \(\lambda\) is small.

### 17.1 What is lambda?

\[ 0\leq\lambda\leq1 \]

It controls how quickly the contribution of longer-horizon estimates decreases.

- \(\lambda=0\): only one-step TD estimation.
- \(\lambda\rightarrow1\): approaches the Monte Carlo-style advantage estimator.
- Intermediate values: combines short and long horizons.

This gives us a controllable bias-variance trade-off.

### 17.2 Deriving the GAE formula

Define the TD residual:

\[ \boxed{ \delta_t= r_t+\gamma\hat V(s_{t+1})-\hat V(s_t) } \]

This is the one-step TD error.

Now consider the two-step advantage:

\[ \hat A_2 = r_t+\gamma r_{t+1} +\gamma^2\hat V(s_{t+2}) -\hat V(s_t) \]

We can rearrange:

\[ \hat A_2=\delta_t+\gamma\delta_{t+1} \]

Similarly:

\[ \hat A_3= \delta_t+\gamma\delta_{t+1} +\gamma^2\delta_{t+2} \]

In general:

\[ \hat A_n = \sum_{l=0}^{n-1}\gamma^l\delta_{t+l} \]

Now take the exponentially weighted combination of n-step estimates.

The resulting GAE estimator is:

\[ \boxed{ \hat A_{GAE}(s_t,a_t) = \sum_{l=0}^{\infty} (\gamma\lambda)^l\delta_{t+l} } \]

Expanding:

\[ \boxed{ \hat A_{GAE} = \delta_t+ \gamma\lambda\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} +\cdots } \]

where \(\delta_{t+l}\) is the one-step Temporal-Difference (TD) error at time step \(t+l\).

\[
\boxed{
\delta_{t+l}
=
r_{t+l}
+\gamma\hat V_\phi(s_{t+l+1})
-\hat V_\phi(s_{t+l})
}
\]

This is the standard GAE expression.

The two parameters have different roles:

| Parameter     | Purpose                                                            |
| ------------- | ------------------------------------------------------------------ |
| \(\gamma\)  | Controls the importance of future rewards                          |
| \(\lambda\) | Controls the mixing of TD residuals / effective estimation horizon |

The product \(\gamma\lambda\) determines the exponential decay of future TD residuals.

The important intuition is:
- One-step TD error tells us how much better or worse the observed outcome was than the critic predicted.
- GAE combines the current TD error with future TD errors.
- \(\lambda\) controls how much weight we give to those future errors.
  

The parameter \(\lambda\) controls the bias-variance trade-off:
- \(\lambda=0\): use only the one-step TD error.
- \(\lambda\) approaching 1: include more future TD errors, approaching a Monte Carlo-style advantage estimate when using a complete trajectory.
- When \(\lambda\) is small, we cut off the future contribution early. This reduces variance but makes the estimate more dependent on the critic.

- When \(\lambda\) is large, we incorporate more future experience. This reduces dependence on the critic but increases variance.

----

#### **\(\delta_{t+l}\): one-step Temporal-Difference (TD) error** 

The difference between the target and the current estimate is called the TD error.

\[ \boxed{ \delta_{t+l} = r_{t+l} +\gamma\hat V_\phi(s_{t+l+1}) -\hat V_\phi(s_{t+l}) } \]

\(\delta_{t+l}\) is the **one-step Temporal-Difference (TD) error at time step&#x20;**\(t+l\).

It measures the difference between:

- The actual reward received plus the critic's estimated value of the next state.
- The critic's estimated value of the current state.


Let's break it down.

**1. Understand each term**

| Term                           | Meaning                                       |
| ------------------------------ | --------------------------------------------- |
| \(r_{t+l}\)                 | Reward received at time \(t+l\)             |
| \(\hat V_\phi(s_{t+l})\)   | Critic's estimated value of the current state |
| \(\hat V_\phi(s_{t+l+1})\) | Critic's estimated value of the next state    |
| \(\gamma\)                   | Discount factor                               |

The TD error tells us whether the observed outcome was better or worse than the critic expected.

- \(\delta_{t+l}>0\): Better than expected.
- \(\delta_{t+l}<0\): Worse than expected.
- \(\delta_{t+l}=0\): Exactly as expected.

**2. Why does GAE sum multiple TD errors?**

Recall:

\[ \hat A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\delta_{t+l} \]

Expanding the first few terms:

\[ \begin{aligned} \hat A_t^{GAE} ={}&\delta_t\\ &+\gamma\lambda\delta_{t+1}\\ &+(\gamma\lambda)^2\delta_{t+2}\\ &+(\gamma\lambda)^3\delta_{t+3}\\ &+\cdots \end{aligned} \]

Notice that each \(\delta\) is a TD error at a different time step.

**Illustrative trajectory**

Each TD error compares the observed outcome with the critic's prediction at that time step.

GAE combines these errors, giving progressively less weight to later ones.

The intuition is that an action's consequences may not be fully visible immediately.

For example, an action at time \(t\) might lead to a better state at \(t+2\). Looking only at \(\delta_t\) might miss some of that information. GAE incorporates subsequent TD errors to capture more of the trajectory's outcome.

**3. Numerical example**

Suppose:

\[ \gamma=0.9,\quad \lambda=0.8 \]

And the observed TD errors are:

\[ \delta_t=2,\quad \delta_{t+1}=1,\quad \delta_{t+2}=-1 \]

Then:

\[ \begin{aligned} \hat A_t^{GAE} &=2+(0.9\times0.8)(1)\\ &\quad +(0.9\times0.8)^2(-1)\\ &=2+0.72-0.5184\\ &=\boxed{2.2016} \end{aligned} \]

The initial TD error is positive, and the later errors modify that initial estimate.

**4. Connect this to what you learned earlier**

Remember the basic Actor-Critic advantage estimator:

\[ \hat A_t = r_t+\gamma\hat V(s_{t+1})-\hat V(s_t) \]

This is simply:

\[ \boxed{\hat A_t=\delta_t} \]

So the relationship is:

| Algorithm                   | Advantage estimate                                                              |
| --------------------------- | ------------------------------------------------------------------------------- |
| Basic one-step Actor-Critic | \(\delta_t\)                                                                  |
| GAE                         | \(\delta_t+\gamma\lambda\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots\) |

**The key insight:** GAE does not introduce a completely new quantity. It takes the familiar one-step TD error and combines TD errors across multiple future time steps.

One practical detail: in a finite trajectory, the sum does not actually run to infinity. It stops at the trajectory boundary, and terminal transitions must be handled correctly.

----
### 17.4 Policy gradient vs Actor-Critic vs GAE

- **Policy gradient** describes the optimization principle used to update the **actor**.
- **Actor-Critic** describes the overall algorithmic architecture: an actor learns a policy, while a critic estimates value.
- **GAE (Generalized Advantage Estimation)** describes a particular method for **estimating the advantage used to update the actor**.


Recall the basic Actor-Critic algorithm:
\[
\underbrace{\hat V_\phi(s)}_{\text{Critic: estimate value}}
\quad\longrightarrow\quad
\underbrace{\hat A(s,a)}_{\text{Estimate advantage}}
\quad\longrightarrow\quad
\underbrace{\nabla_\theta\log\pi_\theta(a|s)\hat A(s,a)}_{\text{Actor: policy gradient}}
\]

The critic provides information about how good an action was. The actor uses that information to improve the policy.

GAE changes the middle part: **how we estimate the advantage.**


**Where GAE fits in Actor-Critic**
- Actor ： Policy \(\pi_\theta(a|s)\)
- Environment interaction ： Collect trajectories \((s_t,a_t,r_t,s_{t+1})\)
- Critic ： Estimate \(\hat V_\phi(s)\)
- GAE advantage estimator ： Combine multiple TD errors to estimate \(\hat A_{\mathrm{GAE}}(s_t,a_t)\)
- Policy gradient update ： Update actor parameters \(\theta\)

The overall algorithm is still an **on-policy Actor-Critic algorithm**. The lecture calls the slide "**Policy gradient with GAE**" because it is focusing on the policy-gradient estimator and, specifically, replacing the basic one-step TD advantage estimate with GAE.

In fact, the lecture's preceding slide explicitly introduces GAE as a way to improve the advantage estimate in a basic Actor-Critic algorithm.

You could accurately call the algorithm **on-policy Actor-Critic with GAE**. The lecture's title is simply more specific about the technique under discussion.



**Three ways to estimate advantage**

All three methods estimate the same underlying quantity:
\[
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t)
\]

**How much better or worse is taking action \(a_t\) than the average outcome expected from state \(s_t\)?**

The difficulty is estimating \(Q^\pi(s_t,a_t)\). We have several ways to do it.


They differ in how much future reward information they use and how much they rely on the critic.

- **1-step TD**
One-step TD only looks one step ahead:
\[
y_t^{(1)}=r_t+\gamma\hat V_\phi(s_{t+1})
\]

This relies heavily on the critic's prediction at the next state.


\[
\hat A_t=\delta_t
\]

Only the immediate TD error; strong bootstrap dependence.


**Cons:** 
What if the critic is inaccurate? Its prediction error can affect our estimate immediately.

An alternative is to observe several actual rewards before bootstrapping from the critic.


- **\(n\)-step return**

\[
\boxed{
G_t^{(n)}
=
r_t+\gamma r_{t+1}
+\cdots+
\gamma^{n-1}r_{t+n-1}
+\gamma^n\hat V_\phi(s_{t+n})
}
\]

Then estimate the advantage as:
\[
\hat A_t^{(n)}=G_t^{(n)}-\hat V(s_t)
\]

Observe several rewards, then bootstrap.

Notice the two components:
- \(G_t^{(n)}\): estimated return after taking action \(a_t\).
- \(\hat V_\phi(s_t)\): estimated average return from the current state.

- **Monte Carlo**

Why not simply observe the entire trajectory and calculate the actual return?
For a complete episode:
\[
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}
\]

Then estimate the advantage using:
\[
\hat A_t=G_t-\hat V(s_t)
\]

This is the Monte Carlo advantage estimator with a learned state-value baseline.

**Important**: 
- **Use the complete observed return; no bootstrap in the return.**
- Monte Carlo advantage estimation does not mean we don't need a critic. We still need the critic to estimate \(V^\pi(s_t)\) as the baseline. We simply don't use it to bootstrap the return.
- The Monte Carlo return \(G_t\) is calculated from actual observed rewards. It does not bootstrap from the critic to estimate the return.

The critic is still used as the baseline.

- **GAE**
\[
\hat A_t^{GAE}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}
\]

Exponentially weighted combination of multiple TD errors, balancing the two extremes.


### 17.5 Policy gradient with  GAE



Procedure:

1\. Collect transitions using the current policy
sample \(\{(s_i,a_i,s_i')\}\) from \(\pi_\theta(a|s)\)

\[ \mathcal D= \{(s_i,a_i,s_i')\}_{i=1}^{B} \]

2\. Calculate critic value targets:

\[ \boxed{ y_i=r(s_i,a_i)+\gamma\hat V_\phi(s_i') } \]
(here use one-step TD targets， \(\hat V_\phi(s_i')\) can use GAE estimator here too,you can also use a multi-step/GAE-style return target for critic training, rather than being restricted to the one-step TD target.)

3\. Train the critic on these targets: 
refit \(\hat V_\phi(s_i)\) to targets \({y_i}\),update the critic using regression

\[ \boxed{ \mathcal L_V(\phi) = \frac{1}{2B} \sum_{i=1}^{B} (\hat V_\phi(s_i)-y_i)^2 } \]

4\. Calculate **GAE advantages**:

\[ \boxed{ \hat A_{GAE}(s_t,a_t) = \sum_{l=0}^{\infty} (\gamma\lambda)^l\delta_{t+l} } \]

where
\[
\delta_t =
r_t+\gamma\hat V_\phi(s_{t+1})-\hat V_\phi(s_t)
\]

This is correct for an infinite-horizon expression. In actual finite trajectories, the sum stops at the trajectory boundary, with appropriate terminal-state handling.


5\. Calculate **policy gradient using GAE**:

\[ \boxed{ \nabla_\theta J(\theta) \approx \sum_t \nabla_\theta\log\pi_\theta(a_t|s_t) \hat A_t } \]


\[
\boxed{
\hat g_\theta=
\frac{1}{NH}
\sum_{i=1}^{N}\sum_{t=1}^{H}
\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})
\hat A_t^{(i)}
}
\]

(in practice, we typically center the advantages \(\hat A_i \) )


6\. Gradient ascent on actor parameters
Update actor parameters

\[ \theta\leftarrow\theta+\alpha_\theta\hat g_\theta \]

Notice that the critic uses **gradient descent** to minimize its loss, while the actor uses **gradient ascent** to maximize the policy objective.

**Other good options:**
- use n-step return estimators
- use Monte Carlo estimato with \( \hat V^\pi(s_t)\) baseline

**Advantage normalization**

The lecture also introduces advantage centering and normalization.

Calculate:

\[ \mu= \frac{1}{NH}\sum_{i,t}\hat A_t^{(i)} \]

\[ \sigma= \sqrt{ \frac{1}{NH} \sum_{i,t} (\hat A_t^{(i)}-\mu)^2 } \]

Then:

\[ \boxed{ \hat A_t^{normalized} = \frac{\hat A_t-\mu}{\sigma} } \]

This is commonly used in PPO implementations.

It helps stabilize optimization by keeping the scale of the advantage estimates more consistent across batches.

**GAE is the first part of implementing PPO.**

The lecture explicitly states that GAE is only the first part of implementing PPO.

The other part involves a different policy-gradient estimator.

We will encounter this when studying PPO's clipped surrogate objective.

The distinction is:

- GAE: improves the advantage estimate.
- PPO clipping: constrains how much the policy changes during optimization.

They solve related but different problems.


# Part 5. Off-Policy Actor-Critic

## 19. Why do we need Off-Policy Actor-Critic?

So far, our algorithms have been primarily on-policy.

This means that the training data is collected using **the current policy**.

For example:

\[ a_t\sim\pi_\theta(a_t|s_t) \]

Then we use that experience to update the same policy.

The problem is **sample efficiency**.

Collecting new experience can be expensive, especially in robotics and continuous-control environments.

Consider a robot:

- Every physical interaction takes time.
- Resetting the environment is expensive.
- Some experiments may damage equipment.
- We want to reuse previously collected transitions.

This motivates the use of a **replay buffer**.

## 20. Replay Buffer

A replay buffer stores previously collected transitions:

\[ \mathcal D= \{(s_i,a_i,r_i,s_i')\} \]

This transition was collected in the past by **an older policy**, say \(\pi_{\text{old}}\).
- \(s_i\): the state we were in.
- \(a_i\): the action actually taken by the old policy.
- \(r_i\): the reward actually received.
- \(s_i'\): the resulting next state.

Instead of discarding experience after an update, we can sample previously collected transitions.

**Replay buffer architecture**
- Environment : Generate transitions
- Replay Buffer: Store previous transitions: 
(s₁,a₁,r₁,s₁'), (s₂,a₂,r₂,s₂'), (s₃,a₃,r₃,s₃')


- Sample mini-batches: Train critic and actor

This allows us to **reuse historical experience.**

However, there is a fundamental problem.


  

**Why does naive Actor-Critic with a replay buffer fail?**

This is one of the most important parts of the lecture.

Suppose an old policy \(\bar\pi\) generated a transition:

\[ (s_i,a_i,s_i') \]

But we now want to optimize a newer policy:

\[ \pi_\theta \]

There are two problems with directly applying the on-policy Actor-Critic algorithm.

### Problem 1: The value target uses the wrong action distribution

Suppose we use:

\[ y_i=r(s_i,a_i)+\gamma V^\pi_\phi(s_i') \]


\[ \mathcal L_V(\phi) = \frac{1}{2B} \sum_{i=1}^{B} (\hat V_\phi(s_i)-y_i)^2  \]


This target is based on a transition generated by **the old policy**.

The desired state value is:

\[ V^\pi(s_i) = \mathbb E_{a\sim\pi(\cdot|s_i)} \left[ r(s_i,a)+\gamma V^\pi(s') \right] \]

The value of state \(s\) under policy \(\pi\) is the expected return when we start at \(s\), choose actions according to \(\pi\), and continue following \(\pi\).
Notice that the policy determines the action distribution.


**Historical transition**

But the historical action was sampled from:

\[ a_i\sim\bar\pi(\cdot|s_i) \]

(This transition actually happened in the environment.)

Thus, the training target is associated with **the old action distribution rather than the current one**.





If we change the policy, we generally change the value function:
\[
V^{\pi_{\text{old}}}(s)
\neq V^{\pi_{\text{new}}}(s)
\]

Why? Because the two policies may choose **different actions**, leading to different rewards and future states.


If we directly use:
\[
r_i+\gamma\hat V(s_i')
\]

to estimate the value of the current policy, we have a problem: **the observed reward \(r_i\) was generated by the old action \(a_i\), not an action sampled from the current policy.**





**A concrete example**
Suppose we have a simple environment with one state, \(s\), and two possible actions:
- Left: reward = 1
- Right: reward = 10
For simplicity, assume the episode terminates immediately after the action.

Our old policy is:
\[
\bar\pi(\text{Left}|s)=0.9
\]

\[
\bar\pi(\text{Right}|s)=0.1
\]

Our new policy is:
\[
\pi_\theta(\text{Left}|s)=0.1
\]

\[
\pi_\theta(\text{Right}|s)=0.9
\]

Now calculate the value of state \(s\).

Under the old policy:
\[
\begin{aligned}
V^{\bar\pi}(s)
&=0.9(1)+0.1(10)\\
&=\boxed{1.9}
\end{aligned}
\]

Under the new policy:
\[
\begin{aligned}
V^\pi(s)
&=0.1(1)+0.9(10)\\
&=\boxed{9.1}
\end{aligned}
\]

Same state, same environment, but different policies produce different state values.

This is the fundamental issue.

----


### Problem 2: The action was generated by an old policy

The ordinary policy-gradient estimator is:

\[ \nabla_\theta\log\pi_\theta(a_i|s_i) \hat A(s_i,a_i) \]

But the action \(a_i\) came from an older policy:

\[ a_i\sim\bar\pi(a|s_i) \]

**It did not come from the current policy.**

Therefore, directly using this action in the current policy-gradient estimator does not give us the ordinary on-policy policy gradient.



Key lesson: Reusing old transitions requires us to handle the mismatch between the behavior policy and the current policy.


## 22. Key idea: Estimate the Q-function instead






How can we fix the first problem?

The question is:
>Given that we are now in state \(s_i'\), what would happen if we followed the current policy from this point onward?


We therefore sample a new action at \(s_i'\),sampled from the latest policy:
\[s_i'\to a_i'\sim\pi_\theta(\cdot\mid s_i')\]

This action is not the action that originally produced \(s_i'\). It is a **hypothetical next action** that the current policy would take after arriving at \(s_i'\).
This is a hypothetical action used to construct the training target. It **does not need to be executed in the environment**.



The lecture's solution is to learn a **Q-function**:

\[ \hat Q_\phi^\pi(s,a) \]


The Q-function changes the question.

Instead of asking:
>What is the value of state \(s_i\) under the current policy?

We ask:
>What is the value of taking this particular action \(a_i\) in state \(s_i\), and then following the current policy afterward?

That is precisely:
\[
Q^{\pi_\theta}(s_i,a_i)
=\
\mathbb E\left[
r_i+\gamma V^{\pi_\theta}(s_i')
\mid s_i,a_i
\right]
\]

Rather than directly estimating **the value of a state using an old action**, we estimate **the value of a specific state-action pair**.

The Q-function can be **trained using historical transitions**, while its target uses **actions sampled from the latest policy.**

### 22.1 Deriving the new Q-function target

Start with the Bellman equation:

\[ Q^\pi(s,a) = \mathbb E \left[ r(s,a)+\gamma V^\pi(s') \right] \]

Now express the state value as **an expectation over the current policy**:

\[ V^\pi(s') = \mathbb E_{a'\sim\pi_\theta(\cdot|s')} [Q^\pi(s',a')] \]

Substituting:

\[ \boxed{ Q^\pi(s,a) = \mathbb E \left[ r(s,a)+ \gamma \mathbb E_{a'\sim\pi_\theta(\cdot|s')} Q^\pi(s',a') \right] } \]

This is the key insight:

**The current policy only needs to determine what happens after the replay transition.** The historical action is treated as a **fixed input** to the Q-function.


This gives us **the new training target**:

\[ \boxed{ y_i= r(s_i,a_i)+ \gamma \mathbb E_{a'\sim\pi_\theta(\cdot|s_i')} [ \hat Q_\phi^\pi(s_i',a') ] } \]

The expectation is approximated by sampling:

\[ a_i'\sim\pi_\theta(\cdot|s_i') \]

Then:

\[ \boxed{ y_i\approx r(s_i,a_i)+ \gamma\hat Q_\phi^\pi(s_i',a_i') } \]

Notice something important:

- The original transition \((s_i,a_i,s_i')\) can **come from the replay buffer**.
- The next action \(a_i'\) is **sampled from the latest policy**.

This is the key change.

### 22.2 Critic update

We now train the Q-network using:


\[ \boxed{ y_i= r(s_i,a_i)+ \gamma \mathbb E_{a'\sim\pi_\theta(\cdot|s_i')} [ \hat Q_\phi^\pi(s_i',a') ] } \]


\[ \boxed{ \mathcal L_Q(\phi) = \frac{1}{2B} \sum_{i=1}^{B} \left( \hat Q_\phi^\pi(s_i,a_i)-y_i \right)^2 } \]

This is a **Bellman regression objective**.

The critic learns to predict **the expected return of historical state-action pairs,** assuming that the future follows **the current policy**.

### 22.3 A concrete example
Imagine a robot navigating a room.

At some point in the past:
- State \(s_i\): robot is near a wall.
- Old policy chooses \(a_i=\text{turn left}\).
- The robot receives reward \(r_i=-1\).
- It reaches state \(s_i'=\text{facing the corridor}\).
This transition is stored in the replay buffer.

Now suppose the current policy has improved. At the corridor, it chooses to move forward.

The Q-function target becomes:
\[
y_i =
-1+
\gamma
\hat Q_\phi^{\pi_\theta}
(\text{facing corridor},\text{move forward})
\]

Notice:
- The historical reward \(-1\) and resulting state are real observations.
- The next action, move forward, is selected by the current policy.
- The Q-value estimates the future return if the current policy is followed from there.
We can learn from old experience while evaluating future behavior under the latest policy.


**Why is it legitimate to use a reward generated by an old policy to train a Q-function for the current policy?**

The answer comes from understanding what a Q-function actually conditions on.

**1. The reward depends on the transition, not on the policy directly**

Recall the definition:
\[
Q^\pi(s,a)
=\
\mathbb E_\pi
\left[
\sum_{k=0}^{\infty}\gamma^k r_{t+k}
\mid s_t=s,a_t=a
\right]
\]

There are two distinct parts:
- The first action \(a_t=a\) is already specified.
- The policy \(\pi\) determines which actions are taken after that first action.
Let's expand the first step:
\[
Q^\pi(s,a)
=
\mathbb E_{s'\sim P}
\left[
r(s,a,s')+\gamma V^\pi(s')
\right]
\]

Notice something important:
\[
r(s,a,s')
\]

The immediate reward is determined by the state, action, and resulting state (or by the reward distribution conditioned on them).

It does not depend directly on whether the action was selected by the old policy or the current policy.

The policy determines the probability of selecting an action. It does not change the environment's reward function.


**2. Apply this to the robot example**

Suppose the environment has the following reward rule:
- Turning left near a wall: reward = -1.
- Moving forward safely: reward = +1.
- Hitting an obstacle: reward = -10.
An old policy performs:
\[
s_i
\xrightarrow[\text{old policy}]{a_i=\text{turn left}}
s_i'
\]

The environment produces:
\[
r_i=-1
\]

This is an actual observation of the environment's reward function for that state-action transition.

Now we want to estimate:
\[
Q^{\pi_\theta}(s_i,a_i)
\]

By definition, this means:
>What is the expected total return if we take the action "turn left" in this state, and then follow the current policy?

The first action has already happened in our historical experience. We don't need to execute it again to know its observed reward.

We can therefore construct:
\[
\boxed{
y_i =
\underbrace{-1}_{\text{observed immediate reward}}
+
\gamma
\underbrace{\hat Q^{\pi_\theta}_\phi
(s_i',\text{move forward})}_{\text{estimated future return}}
}
\]

The old reward is valid because we are evaluating the same state-action transition, not because the old policy is equivalent to the new policy.


**3. Why this is mathematically valid**


Let's compare two policies:
- \(\pi_{\text{old}}\): generated the historical transition.
- \(\pi_{\text{new}}\): the policy we want to evaluate.
The Q-function for the new policy is:
\[
Q^{\pi_{\text{new}}}(s,a)
=
\mathbb E
\left[
r_t+\gamma V^{\pi_{\text{new}}}(s_{t+1})
\mid s_t=s,a_t=a
\right]
\]

The transition distribution is:
\[
s_{t+1}\sim P(s'|s,a)
\]

It is the environment's transition distribution, not the policy's distribution.

Once \(s\) and \(a\) are fixed, the environment doesn't care which policy selected \(a\).

Therefore, if the old policy generated a sample with the same \(s,a\), its observed reward and next state are valid samples from the environment dynamics needed by the new policy's Bellman equation.

This is the fundamental property that makes replay-based off-policy learning possible.


**4. One final numerical thought experiment**

Suppose the robot reaches the same corridor state \(s'\) through two different historical experiences:
|Experience	| Previous action | 	Observed reward |	Next state
|-----------| ----------------|-------------------|----------
|A	        | Turn left       |	-1	              | Corridor
|B	        | Turn right	    |  +2	              | Corridor

The current policy now always chooses to move forward from the corridor.

The two Q-function targets are:
\[
y_A=-1+\gamma Q(s',\text{forward})
\]

\[
y_B=2+\gamma Q(s',\text{forward})
\]

Both are valid training samples, even though they came from different old policies or different historical actions.

The future-value estimate is the same because both transitions lead to the same state and we are evaluating the same current policy from that state. The immediate rewards differ because the preceding transitions differ.

A useful reasoning check: If the old policy took action turn left and the current policy would never take turn left, can the critic still learn \(Q^{\pi_{\text{new}}}(s,\text{turn left})\) from that historical transition?

Yes—provided that transition is representative of the same environment dynamics. The critic is learning the value of that state-action pair followed by the current policy, not merely memorizing actions the current policy prefers.

One caveat: this is a statement about the Bellman target and the value being estimated. In practice, neural-network approximation, limited replay coverage, and distribution shift can still make the estimate inaccurate.



## 23. How do we update the actor?

We have solved the critic's problem.

But what about the actor?

We still want to optimize:

\[ J(\theta) = \mathbb E_{s\sim\rho^\pi} \left[ \mathbb E_{a\sim\pi_\theta(\cdot|s)} Q^\pi(s,a) \right] \]

The lecture introduces a useful approach.

We can use historical states from the replay buffer, but **sample fresh actions from the current policy.**

For each stored state \(s_i\):

\[ a_i^\pi\sim\pi_\theta(a|s_i) \]

Then calculate:

\[ \boxed{ \nabla_\theta J(\theta) \approx \frac{1}{B} \sum_{i=1}^{B} \nabla_\theta \log\pi_\theta(a_i^\pi|s_i) \hat Q_\phi^\pi(s_i,a_i^\pi) } \]

Notice the distinction:

| Component                   | Data source                        |
| --------------------------- | ---------------------------------- |
| State \(s_i\)             | Replay buffer                      |
| Historical action \(a_i\) | Replay buffer, for critic training |
| Actor action \(a_i^\pi\)  | Current policy                     |
| Q-value                     | Learned Q-network                  |

The actor **does not use the historical action for its policy-gradient update.**

This resolves the action-distribution mismatch in the naive approach.

**Is there still a problem?** 
Yes.

The states in the replay buffer were generated under older policies.

Therefore, their distribution may differ from the state distribution of the current policy.

The lecture explicitly acknowledges this limitation on page 30.

The intuition is:

We want to optimize the policy over states encountered by the current policy, but we are training over a broader distribution of historical states.

The lecture's approach accepts this approximation.

It is a practical compromise rather than an exact correction of the state-distribution mismatch.

## 24. An implementation trick: Reparameterization

The lecture now makes an important transition.

Look at the actor gradient:

\[ \nabla_\theta J(\theta) = \mathbb E_{a\sim\pi_\theta(a|s)} \left[ \nabla_\theta\log\pi_\theta(a|s) Q(s,a) \right] \]

This is the familiar likelihood-ratio or score-function gradient.

But we have another possibility.

if **the actions are continuous** and given by a paramettric distribution like Gaussian, 
What if we directly differentiate the Q-function through the sampled action?

That is the reparameterization trick.

### 24.1 The problem with ordinary sampling

Suppose the actor produces a Gaussian distribution:

\[ \pi_\theta(a|s) = \mathcal N(\mu_\theta(s),\sigma_\theta(s)) \]

A normal sampling operation is:

\[ a\sim\mathcal N(\mu_\theta(s),\sigma_\theta(s)) \]

The sampled action is stochastic.

We want to calculate:

\[ \nabla_\theta Q_\phi(s,a) \]

However, ordinary sampling does not provide a straightforward differentiable path from the actor parameters to the sampled action.

### 24.2 Reparameterize the random variable

Instead, introduce an independent random variable:

\[ \epsilon\sim\mathcal N(0,1) \]

Then construct the action as: 
**the sampled action \(a\) is itself a function of the actor parameters \(\theta\).**

\[ \boxed{ a=\mu_\theta(s)+\sigma_\theta(s)\epsilon } \]

That's the defining idea of the reparameterization trick: instead of sampling an action directly from a **parameterized probability distribution**, we express the sampled action as a **differentiable transformation of parameter-independent noise**.


Now the stochasticity comes from \(\epsilon\), which is independent of the model parameters.

**Differentiable transformation**
\[
a=\mu_\theta(s)+\sigma_\theta(s)\epsilon
\]

The action is a differentiable function of:

- Actor parameters \(\theta\).
- \(\mu_\theta(s)\) and \(\sigma_\theta(s)\) depend on \(\theta\).
- State \(s\).
- Random noise \(\epsilon\), \(\epsilon\) is sampled independently of \(\theta\).
- Therefore, \(a\) is now an explicit differentiable function of \(\theta\).

We can calculate **differentiating through the sampled action**:
\[
\frac{\partial a}{\partial\theta}
=\
\frac{\partial\mu_\theta(s)}{\partial\theta}
+
\epsilon\frac{\partial\sigma_\theta(s)}{\partial\theta}
\]

This is the reparameterization trick.

### 24.3 Deriving the gradient

**Objective approximation**： 
Calculate the expected Q-value of actions generated by the actor.


\[ J(\theta) = \mathbb E_{a\sim\pi_\theta(a|s)} [Q_\phi(s,a)] \]

After **reparameterization**:

\[ J(\theta) = \mathbb E_{\epsilon\sim\mathcal N(0,1)} \left[ Q_\phi \left( s,\mu_\theta(s)+\sigma_\theta(s)\epsilon \right) \right] \]

This estimates the expected Q-value of actions generated by the current actor.

**Differentiate the objective**
\[
\nabla_\theta J(\theta)
\approx
\frac1B\sum_i\nabla_\theta Q_\phi(s_i,a_i)
\]

Apply automatic differentiation to the computational graph.



**Expand using the chain rule**
Since \(\epsilon\) is independent of \(\theta\), we can differentiate through the deterministic transformation:

Since \(Q_\phi\) depends on \(\theta\) through the action \(a_i\), we apply the chain rule:

\[
\nabla_\theta Q_\phi(s,a_i)
=\
\underbrace{\nabla_a Q_\phi(s,a_i)}_{\text{How Q changes with action}}
\underbrace{\frac{\partial a_i}{\partial\theta}}_{\text{How action changes with actor parameters}}
\]


\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E_\epsilon \left[ \nabla_a Q_\phi(s,a) \frac{\partial a}{\partial\theta} \right] } \]

Now differentiate the action:
\[
a_i=\mu_\theta(s_i)+\sigma_\theta(s_i)\epsilon_i
\]

Because \(\epsilon_i\) is independent of \(\theta\):

\[ \frac{\partial a}{\partial\theta} = \frac{\partial\mu_\theta(s)}{\partial\theta} + \epsilon \frac{\partial\sigma_\theta(s)}{\partial\theta} \]

Therefore:

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb E_\epsilon \left[ \nabla_a Q_\phi(s,a) \left( \nabla_\theta\mu_\theta(s) + \epsilon\nabla_\theta\sigma_\theta(s) \right) \right] } \]



### 24.4 Score-function approach VS Reparameterization approach

There are two different ways to ask **how changing the actor parameters affects expected return**:

**Score-function approach**:
How does changing the policy parameters change the probability of selecting this action?

\[
\nabla_\theta\log\pi_\theta(a|s)
\]

**Reparameterization approach**:
If I change the actor parameters, how does the sampled action itself change, and how does that change affect Q?

\[
\nabla_a Q_\phi(s,a)
\frac{\partial a}{\partial\theta}
\]

Both estimate the gradient of an expected objective, but they use different mathematical routes.

A useful mental model: REINFORCE differentiates the probability of an action; reparameterization differentiates the action generated by the policy.

The important difference are:

|Aspect    |  Score-function gradient               | Reparameterized gradient                                    |
|--------- | ------------------------------------------------ | ----------------------------------------------------------- |
| sampling |  \(a\sim\pi_\theta\)  |       \(a=f_\theta(\epsilon)\)       |
| Randomness| Sample action directly	| Sample independent noise |
|  Noise   |  Implicit in sampling	| Explicit, parameter-independent     |
| Gradient path  | Differentiates log probability ,Through \(\log\pi_\theta(a\mid s)\)                 | Differentiates through sampled action \(a\)|  action                       |
|  | Uses \(\nabla_\theta\log\pi_\theta(a\|s)\)   | Uses \(\nabla_a Q(s,a)\frac{\partial a}  {\partial\theta}\) |
| differentiable Q w\.r.t. action  | Does not require  | Requires                     |
|  | Often higher variance                            | Often lower variance for suitable continuous distributions  |
| Typical application | 	General stochastic policies: REINFORCE	 | Differentiable continuous distributions: SAC and other reparameterized methods |

The reparameterization trick is particularly useful for continuous-action reinforcement learning，because it provides **a pathwise gradient through the sampled action**.


**The key takeaway:**

Reparameterization does not remove randomness from the policy. It changes **how we represent that randomness**.

Instead of directly sampling \(a\) from a parameterized distribution, we sample independent noise \(\epsilon\), then transform it into an action using a differentiable function.

That makes it possible for PyTorch's autograd to propagate gradients from the critic, through the sampled action, and back into the actor parameters.

This is the mathematical foundation of the pathwise gradient estimator used in modern continuous-action algorithms such as SAC.




###  24.5 Off-policy actor-critic with reparameterization

Procedure:

1\. Collect transitions using the old policy and store \(\{(s_i,a_i,s_i')\}\) to buffer 


\[ \mathcal D= \{(s_i,a_i,s_i')\}_{i=1}^{B} \]

2\. Calculate critic value targets with Q-Value:

\[ \boxed{ y_i= r(s_i,a_i)+ \gamma \mathbb E_{a'\sim\pi_\theta(\cdot|s_i')} [ \hat Q_\phi^\pi(s_i',a') ] } \]

3\. Train the critic on these targets: 
refit \(\hat Q_\phi^\pi(s_i,a_i)\) to targets \({y_i}\),update the critic using regression

\[ \boxed{ \mathcal L_V(\phi) = \frac{1}{2B} \sum_{i=1}^{B} (\hat Q_\phi^\pi(s_i,a_i) -y_i)^2 } \]

4\. Calculate **policy gradient using reparameterization**:

the actor objective (or a Monte Carlo estimate of the objective):

\[ \boxed{ \nabla_\theta J(\theta) \approx \sum_i \nabla_\theta \hat Q^\pi_\phi(s, \mu_\theta(s) + \sigma _\theta(s)\epsilon_i) } \]



5\. Gradient ascent on actor parameters, Update actor parameters

\[ \theta\leftarrow\theta+\alpha \nabla_\theta J(\theta)\]

Backpropagate through critic and actor
\[
\nabla_a Q_\phi
\frac{\partial a}{\partial\theta}
\]

- This gradient can be computed using automatic differentiation.
- The critic's parameters \(\phi\) are **held fixed during the actor update**. 
- Gradients flow through the critic with respect to its action input, but the critic itself is not updated in this step.



## 25 Differentiate through the sampled action

The key to understanding this is to understand **what happens to the computational graph when we sample an action**.

When I say:

- "Differentiate through the sampled action"
- "Pathwise gradient through the sampled action"

I mean that **PyTorch can calculate how a change in the actor's parameters changes the sampled action, and then how that action change affects the critic's output.**

The gradient travels through this entire chain:

\[ \boxed{ \theta \longrightarrow (\mu_\theta,\sigma_\theta) \longrightarrow a \longrightarrow Q_\phi(s,a) \longrightarrow J(\theta) } \]

Let's build this from the mathematical definition and then inspect exactly what PyTorch does during `backward()`.

**1. First, why do we need a reparameterization trick?**

Suppose our actor is a Gaussian policy:

\[ \pi_\theta(a|s) = \mathcal N(\mu_\theta(s),\sigma_\theta^2(s)) \]

The actor outputs two things:

- \(\mu_\theta(s)\): mean action.
- \(\sigma_\theta(s)\): standard deviation, controlling exploration.

We want to maximize the expected Q-value:

\[ J(\theta)= \mathbb E_{a\sim\pi_\theta(a|s)} [Q_\phi(s,a)] \]

The challenge is that \(a\) is randomly sampled from a distribution whose parameters depend on \(\theta\).

We need to calculate:

\[ \frac{\partial J}{\partial\theta} \]

There are two possible approaches.

**Approach A — Score-function estimator**

Sample an action and differentiate its log probability:

\[ \nabla_\theta J = \mathbb E_a \left[ Q_\phi(s,a) \nabla_\theta\log\pi_\theta(a|s) \right] \]

**Approach B — Reparameterization**

Instead of treating the sampled action as an opaque random result, express it as a mathematical function:

\[ \boxed{ a=\mu_\theta(s)+\sigma_\theta(s)\epsilon } \]

where:

\[ \epsilon\sim\mathcal N(0,1) \]

Now the random variable \(\epsilon\) is independent of \(\theta\).

The randomness has been separated from the actor's parameters.

This is the fundamental transformation.

**2. What exactly does "differentiate through the sampled action" mean?**

Let's use a very simple example.

Suppose:

\[ \mu_\theta=2,\qquad \sigma_\theta=0.5 \]

and we sample:

\[ \epsilon=1 \]

Then:

\[ a=\mu_\theta+\sigma_\theta\epsilon =2+0.5(1)=2.5 \]

Suppose the critic is:

\[ Q_\phi(a)=-(a-4)^2 \]

The actor wants to maximize this Q-value.




**Our computational graph is:**

**Actor parameter** : \(\mu_\theta=2\)

**Reparameterization**

\[ a=\mu_\theta+0.5\times1 \]

\[ a=2.5 \]

**Critic**

\[ Q(a)=-(a-4)^2 \]

\[ Q(2.5)=-2.25 \]

**Objective** : Maximize \(Q=-2.25\)

Now let's calculate the gradient manually.

First, differentiate the critic with respect to the action:

\[ \frac{\partial Q}{\partial a} = -2(a-4) \]

At \(a=2.5\):

\[ \frac{\partial Q}{\partial a} = -2(2.5-4)=3 \]

Next, differentiate the action with respect to the actor's mean:

\[ \frac{\partial a}{\partial\mu_\theta}=1 \]

Apply the chain rule:

\[ \frac{\partial Q}{\partial\mu_\theta} = \frac{\partial Q}{\partial a} \frac{\partial a}{\partial\mu_\theta} \]

\[ =3\times1=3 \]

Therefore, gradient ascent updates the mean in the positive direction:

\[ \mu_{\text{new}}=\mu_{\text{old}}+\alpha(3) \]

The action increases, moving closer to 4, where the critic's Q-value is maximized.

**This is what differentiating through the sampled action means:** PyTorch calculates the gradient of Q with respect to the action, then propagates that gradient backward through the action-generation equation to the actor parameters.

**3. How does PyTorch implement this?**

PyTorch provides two sampling methods for probability distributions:

```python
action = distribution.sample()
```

and

```python
action = distribution.rsample()
```

The difference is crucial.

| Method      | What happens?                                        | Gradient through distribution parameters? |
| ----------- | ---------------------------------------------------- | ----------------------------------------- |
| `sample()`  | Draws a random sample                                | No                                        |
| `rsample()` | Draws a sample using a differentiable transformation | Yes                                       |

For a Gaussian distribution, `rsample()` effectively performs:

```python
epsilon = torch.randn_like(mean)action = mean + std * epsilon
```

PyTorch records the operations that produce `action` in its computational graph.

Let's implement the numerical example.

**4. Minimal PyTorch implementation**

```python
import torch
import torch.nn as nn
from torch.distributions import Normal

# Actor parameters (simplified: directly learn mean and std)
mean = nn.Parameter(torch.tensor(2.0))
log_std = nn.Parameter(torch.tensor(-0.693147))  # std = 0.5

actor_optimizer = torch.optim.SGD([mean, log_std], lr=0.1)

# A simple critic: Q(a) = -(a - 4)^2
def critic(action):
    return -(action - 4.0) ** 2

# Construct Gaussian policy
std = log_std.exp()
distribution = Normal(mean, std)

# Reparameterized sampling
action = distribution.rsample()

# Evaluate sampled action using critic
q_value = critic(action)

# We want to MAXIMIZE Q, but PyTorch minimizes loss
actor_loss = -q_value

# Backpropagation
actor_optimizer.zero_grad()
actor_loss.backward()

print("Sampled action:", action.item())
print("Q-value:", q_value.item())
print("Gradient of mean:", mean.grad.item())
print("Gradient of log_std:", log_std.grad.item())

# Gradient ascent on expected Q (implemented as loss minimization)
actor_optimizer.step()


```

The random action will vary between executions, but the gradient calculation follows the same mechanism.

**What happens during&#x20;**`actor_loss.backward()`**?**

Let's trace the operations.

**Forward pass**

1. Construct the Gaussian distribution using `mean` and `std`.
2. Generate random noise \(\epsilon\).
3. Calculate `action = mean + std * epsilon`.
4. Pass `action` into the critic.
5. Calculate `actor_loss = -q_value`.

**Backward pass**

PyTorch applies the chain rule backward through the recorded operations:

\[ \frac{\partial L}{\partial\mu} = \underbrace{\frac{\partial L}{\partial Q}}_{-1} \cdot \underbrace{\frac{\partial Q}{\partial a}}_{\text{Critic}} \cdot \underbrace{\frac{\partial a}{\partial\mu}}_{1} \]

For the standard deviation:

\[ \frac{\partial L}{\partial\log\sigma} = \frac{\partial L}{\partial Q} \frac{\partial Q}{\partial a} \frac{\partial a}{\partial\sigma} \frac{\partial\sigma}{\partial\log\sigma} \]

Since:

\[ a=\mu+\sigma\epsilon \]

and:

\[ \sigma=e^{\log\sigma} \]

we have:

\[ \frac{\partial a}{\partial\sigma}=\epsilon \]

\[ \frac{\partial\sigma}{\partial\log\sigma}=\sigma \]

Therefore:

\[ \boxed{ \frac{\partial L}{\partial\log\sigma} = -\frac{\partial Q}{\partial a}\epsilon\sigma } \]

Notice that the actor learns not only how to adjust its mean, but also how to adjust its standard deviation.

That is how the policy can learn its action distribution through the critic's feedback.

**5. What happens if we use&#x20;**`sample()`**&#x20;instead?**

Try changing:

```
action = distribution.rsample()
```

to:

```
action = distribution.sample()
```

The sampled action no longer has an autograd path back to `mean` or `log_std`.

Consequently, `actor_loss.backward()` cannot calculate the pathwise gradient through the action. In this simple example, the loss will not have a gradient path to the actor parameters.

This is why `rsample()` is important for reparameterized policy optimization.

**Important:** `sample()` does not mean the policy gradient is mathematically impossible. We can still use the score-function estimator, which differentiates the log probability rather than differentiating through the sampled action.

**6. What about a real Actor-Critic network?**

In actual reinforcement learning, the actor and critic are neural networks:

- Actor: state \(\rightarrow\) Gaussian distribution parameters.
- Critic: state and action \(\rightarrow\) Q-value.

For example:

```python
# Actor produces a Gaussian distribution
mean, log_std = actor(states)
std = log_std.exp()

distribution = Normal(mean, std)

# IMPORTANT: reparameterized sampling
actions = distribution.rsample()

# Freeze critic parameters during actor optimization
for p in critic.parameters():
    p.requires_grad_(False)

# Critic evaluates actions generated by current actor
q_values = critic(states, actions)

# Maximize expected Q-value
actor_loss = -q_values.mean()

actor_optimizer.zero_grad()
actor_loss.backward()
actor_optimizer.step()

# Restore critic gradients for subsequent critic training
for p in critic.parameters():
    p.requires_grad_(True)
```

Here is the subtle point:

**We freeze the critic's parameters, but we do NOT stop gradients from flowing through the critic to its action input.**

Why?

We want:

\[ \frac{\partial Q_\phi(s,a)}{\partial a} \]

But we do not want to update:

\[ \frac{\partial Q_\phi(s,a)}{\partial\phi} \]

during the actor update.

The critic acts like a differentiable evaluator that tells the actor which direction to change its actions.

**Actor update: which gradients flow?**
- **Actor parameters&#x20;**\(\theta\) : Gradient flows
- **Reparameterized action&#x20;**\(a\) : Gradient flows
- **Critic&#x20;**\(Q_\phi(s,a)\) : ifferentiate with respect to action \(a\), not critic parameters \(\phi\) | Parameters frozen
- **Actor loss**

This is a common source of confusion: freezing a network's parameters does not mean freezing its output with respect to its inputs.



## 25. Soft Actor-Critic (SAC)

The final slide introduces Soft Actor-Critic.

SAC is a practical off-policy Actor-Critic algorithm.

It combines:

1. A replay buffer.
2. A Q-function critic.
3. A stochastic actor.
4. Reparameterized policy gradients.
5. Entropy regularization.

The lecture notes that SAC uses additional techniques for Q-function estimation, which will be covered in the Q-learning lectures.

It also introduces entropy regularization, which will be covered later.




### 25.1 Why introduce entropy?

An ordinary policy objective tries to maximize expected reward:

\[ J(\pi)= \mathbb E_\pi \left[ \sum_t\gamma^t r_t \right] \]

SAC adds an entropy term:

\[ J(\pi) = \mathbb E_\pi \left[ \sum_t \gamma^t \left( r_t+\alpha\mathcal H(\pi(\cdot|s_t)) \right) \right] \]

Where:

- \(\mathcal H(\pi)\): policy entropy.
- \(\alpha\): temperature parameter controlling the importance of entropy.

The objective now encourages both:

- High expected reward.
- Sufficient policy stochasticity.

This is useful because excessive exploitation too early can lead to poor local solutions.

Entropy encourages exploration and maintains action diversity.

### 25.2 Connecting the lecture's final algorithm to SAC

## Evolution of the Actor-Critic family

1. REINFORCE

   Monte Carlo policy gradient.
2. Basic Actor-Critic

   Actor + state-value critic.
3. A3C / A2C

   Parallel or batched Actor-Critic learning.
4. GAE + PPO

   Improved advantage estimation and more controlled policy optimization.
5. Off-Policy Actor-Critic

   Replay buffer + Q-function + current-policy actions.
6. SAC

   Off-policy learning + reparameterization + entropy regularization.

One distinction worth remembering: PPO is an on-policy algorithm, whereas SAC is an off-policy algorithm. They share the Actor-Critic framework, but use different optimization mechanisms.


# Part 6. Practical Implementation

## 26. Implementing Actor-Critic with PyTorch

Let's translate the lecture's mathematics into an implementation.

We'll start with a simple on-policy Actor-Critic using:

- A categorical policy for discrete actions.
- A state-value network.
- One-step TD advantage estimation.

### 26.1 Actor network

The actor outputs action probabilities:

\[ \pi_\theta(a|s)=\operatorname{Softmax}(f_\theta(s)) \]

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, state):
        logits = self.network(state)
        return Categorical(logits=logits)
```

The output is a probability distribution over possible actions.

We sample an action:

```python
dist = actor(state)
action = dist.sample()

log_prob = dist.log_prob(action)
```

### 26.2 Critic network

The critic predicts the expected return:

\[ \hat V_\phi(s) \]

```python
class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        return self.network(state).squeeze(-1)
```

### 26.3 Training step

The following is a simplified one-transition update. It assumes that the environment provides `next_state`, `reward`, and `terminated`.

```python
def update_actor_critic(
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    state,
    action,
    reward,
    next_state,
    terminated,
    gamma=0.99,
):
    # 1. Calculate current and next state values
    value = critic(state)

    with torch.no_grad():
        next_value = critic(next_state)

        # Do not bootstrap beyond a terminal state
        target = reward + gamma * (
            1.0 - float(terminated)
        ) * next_value

    # 2. Calculate TD error / advantage
    advantage = target - value

    # 3. Update critic
    critic_loss = F.mse_loss(value, target)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()

    # 4. Update actor
    dist = actor(state)
    log_prob = dist.log_prob(action)

    actor_loss = -(log_prob * advantage.detach())

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    return {
        "actor_loss": actor_loss.item(),
        "critic_loss": critic_loss.item(),
        "advantage": advantage.detach().item()
    }
```

Important implementation details:

1. The target is detached from the critic's computational graph.
2. The actor's advantage is detached because the actor should not update the critic through this loss.
3. The critic and actor have separate optimizers.
4. A terminated episode must not bootstrap from the next state.
5. A time-limit truncation is different from a true terminal transition: when appropriate, it should bootstrap from the final observation.

This is an educational minimal implementation, not a complete production RL trainer.

## 27. Implementing GAE

For practical PPO implementations, GAE is particularly important.

Here is a compact implementation using backward recursion.

```python
def compute_gae(
    rewards,
    values,
    next_values,
    terminated,
    gamma=0.99,
    lam=0.95,
):
    """
    rewards:    [T]
    values:     [T]
    next_values:[T]
    terminated: [T]
    """

    advantages = torch.zeros_like(rewards)
    gae = 0.0

    for t in reversed(range(len(rewards))):

        non_terminal = 1.0 - terminated[t].float()

        delta = (
            rewards[t]
            + gamma * non_terminal * next_values[t]
            - values[t]
        )

        gae = (
            delta
            + gamma * lam * non_terminal * gae
        )

        advantages[t] = gae

    returns = advantages + values

    return advantages, returns
```

The key operation is:

```
gae = delta + gamma * lam * gae
```

This implements:

\[ \hat A_t= \delta_t+\gamma\lambda\hat A_{t+1} \]

The return targets for the critic are:

\[ \boxed{ \hat R_t=\hat A_t+\hat V(s_t) } \]

This is a common way to construct PPO critic targets.

For vectorized environments, you also need correct trajectory-boundary masks, including separate treatment of terminal and truncated transitions.

# Part 7. Putting Everything Together

## 28. Comparing the major algorithms

The following table summarizes the most important distinctions from the lecture.

| Algorithm          | Critic                     | Advantage / gradient estimator | Replay buffer | Learning type |
| ------------------ | -------------------------- | ------------------------------ | ------------- | ------------- |
| REINFORCE          | No learned critic required | Monte Carlo return             | No            | On-policy     |
| Basic Actor-Critic | \(V(s)\)                 | One-step TD                    | No            | On-policy     |
| A3C                | \(V(s)\)                 | TD advantage                   | No            | On-policy     |
| GAE                | \(V(s)\)                 | Weighted TD residuals          | No            | On-policy     |
| PPO                | \(V(s)\)                 | GAE + clipped policy objective | No            | On-policy     |
| SAC                | \(Q(s,a)\)               | Reparameterized gradient       | Yes           | Off-policy    |

A useful conceptual distinction:

- REINFORCE learns the policy directly from sampled returns.
- Actor-Critic learns a value function to provide a better learning signal.
- GAE improves how that learning signal is estimated.
- PPO improves how the policy is updated.
- SAC changes the learning setup to support off-policy learning and continuous control.

## 29. The most important mathematical relationships

These equations are worth memorizing because they connect almost the entire lecture.

1. State-value function

\[ V^\pi(s)=\mathbb E_{a\sim\pi}[Q^\pi(s,a)] \]

2. Advantage function

\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \]

3. Bellman equation

\[ Q^\pi(s,a)= \mathbb E[r+\gamma V^\pi(s')] \]

4. TD residual

\[ \delta_t=r_t+\gamma V(s_{t+1})-V(s_t) \]

5. n-step advantage

\[ A_n= \sum_{k=0}^{n-1}\gamma^k r_{t+k} +\gamma^n V(s_{t+n})-V(s_t) \]

6. GAE

\[ \boxed{ \hat A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\delta_{t+l} } \]

7. Actor policy gradient

\[ \nabla_\theta J \approx \mathbb E[ \nabla_\theta\log\pi_\theta(a|s) \hat A(s,a)] \]

8. Reparameterization

\[ a=\mu_\theta(s)+\sigma_\theta(s)\epsilon \]

## 30. Common misconceptions to avoid

| Misconception                                                   | Correct understanding                                                        |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| \(V(s)\) and \(Q(s,a)\) are interchangeable                 | They condition on different information                                      |
| Advantage is simply reward                                      | It measures action quality relative to the state baseline                    |
| A baseline must be accurate to preserve unbiasedness            | Any action-independent state baseline preserves the expected policy gradient |
| TD is always better than Monte Carlo                            | TD reduces variance but can introduce bias                                   |
| GAE is another name for TD                                      | GAE combines multiple horizons through weighted TD residuals                 |
| PPO and GAE are the same algorithm                              | GAE estimates advantages; PPO constrains policy updates                      |
| Replay buffers can be added directly to on-policy Actor-Critic  | Historical policy actions require special treatment                          |
| Reparameterization and likelihood-ratio gradients are identical | They are different gradient estimators                                       |
| SAC is simply PPO with a replay buffer                          | SAC uses a different off-policy Q-learning and entropy-regularized framework |

# Part 8. Knowledge Check and Exercises

I recommend working through these questions rather than simply rereading the equations.

## Level 1 — Understand the theory

Conceptual quiz

0/5 answered

1. What is the fundamental difference between V(s) and Q(s,a)?

V predicts immediate reward; Q predicts future reward

V conditions on state; Q conditions on state and action

V is for discrete actions; Q is for continuous actions

2. Why can we subtract a state-dependent baseline without changing the expected policy gradient?

Because the baseline is always zero

Because the expected score function over actions is zero

Because the baseline equals the reward

3. What is the main limitation of a one-step TD advantage?

It requires a complete trajectory

It cannot use a value network

It can be biased when the critic is inaccurate

4. What happens to GAE when λ = 0?

It becomes one-step TD advantage

It becomes Monte Carlo advantage

It removes the discount factor

5. Why does naive replay-buffer Actor-Critic fail?

The replay buffer is too small

Historical actions and state distributions may not match the current policy

Neural networks cannot train on old data

Check answers

## Level 2 — Mathematical exercises

Exercise 1: Calculate the TD advantage

Given:

\[ r_t=5,\quad \gamma=0.9 \]

\[ V(s_t)=10,\quad V(s_{t+1})=20 \]

Calculate:

\[ \delta_t=r_t+\gamma V(s_{t+1})-V(s_t) \]

Then explain whether the actor should increase or decrease the probability of the sampled action.

Exercise 2: Compare n-step returns

Given:

\[ r_t=2,\quad r_{t+1}=3,\quad r_{t+2}=4 \]

\[ \gamma=0.9,\quad V(s_{t+3})=10 \]

Calculate the 1-step, 2-step, and 3-step advantage estimates.

Explain what happens when the critic's prediction is inaccurate.

Exercise 3: Derive GAE

Starting with:

\[ \delta_t=r_t+\gamma V(s_{t+1})-V(s_t) \]

Prove:

\[ A_2=\delta_t+\gamma\delta_{t+1} \]

Then derive the general n-step relationship.

## Level 3 — Engineering lab

I recommend the following implementation sequence:

| Stage | Project               | Learning objective                           |
| ----- | --------------------- | -------------------------------------------- |
| 1     | REINFORCE on CartPole | Establish a baseline                         |
| 2     | One-step Actor-Critic | Implement actor and critic                   |
| 3     | n-step Actor-Critic   | Experiment with bootstrap horizons           |
| 4     | GAE                   | Compare different lambda values              |
| 5     | PPO                   | Implement clipped policy optimization        |
| 6     | SAC                   | Build an off-policy continuous-control agent |

For evaluation, track:

- Episode reward.
- Episode length.
- Critic loss.
- Policy loss.
- Advantage mean and standard deviation.
- Training sample efficiency.
- Performance across multiple random seeds.

A particularly useful experiment is to compare:

\[ \lambda\in\{0,0.5,0.9,0.95,1.0\} \]

Keep the environment, network architecture, and other hyperparameters fixed. Compare learning curves and critic prediction errors.

This will help you understand the bias-variance trade-off empirically rather than just mathematically.

# Part 9. How Lecture 6 Connects to Modern AI

Since Actor-Critic is also an important foundation for modern reinforcement learning applied to LLMs, there are several connections worth understanding.

| Lecture 6 concept | Connection to modern AI                                        |
| ----------------- | -------------------------------------------------------------- |
| Policy network    | LLM policy generating tokens                                   |
| State             | Prompt and generated context                                   |
| Action            | Next token or token sequence                                   |
| Reward            | Human preference or reward-model score                         |
| Value function    | Critic estimating expected future reward                       |
| Advantage         | How much better an action is than expected                     |
| Policy gradient   | Updating model parameters to improve generation                |
| GAE               | Advantage estimation in PPO-based RLHF                         |
| Entropy           | Maintaining policy diversity                                   |
| Replay buffer     | Reusing previously collected experience in off-policy learning |

### 31.1 Actor-Critic in RLHF

Consider a language model:

\[ \pi_\theta(y_t|x,y_{\<t}) \]

Where:

- \(x\): user prompt.
- \(y_{\<t}\): previously generated tokens.
- \(y_t\): next generated token.

The language model acts as the actor.

A value model estimates the expected future reward from the current generation context:

\[ V_\phi(x,y_{\leq t}) \]

The advantage measures whether a generated token or action sequence performs better than expected.

A simplified policy-gradient objective becomes:

\[ \nabla_\theta J(\theta) \approx \mathbb E \left[ \sum_t \nabla_\theta\log\pi_\theta(y_t|x,y_{\<t}) \hat A_t \right] \]

This is the same basic mathematical structure from the lecture.

In PPO-based RLHF, GAE is commonly used to estimate advantages, and the PPO objective constrains policy updates.

There are additional details in real RLHF implementations, including reward-model scores, KL penalties against a reference policy, value-function training, and sequence-level reward allocation.

The important conceptual point is that Actor-Critic provides a foundation for understanding how LLMs can be optimized using reinforcement learning.

# 32. Final Summary: The Big Picture

The entire lecture can be understood as solving three progressively harder problems.

Problem 1: How can we reduce policy-gradient variance?

REINFORCE uses sampled returns, which can have high variance.

Solution: Learn a value function and calculate an advantage.

State value + Advantage

Problem 2: How can we estimate advantages more effectively?

One-step TD has low variance but depends heavily on critic accuracy. Monte Carlo has higher variance.

Solution: Combine multiple n-step returns.

GAE

Problem 3: How can we reuse historical experience?

On-policy algorithms require fresh experience from the current policy.

Solution: Learn Q-functions, use replay buffers, and use reparameterized gradients for continuous actions.

Off-policy Actor-Critic / SAC

## My recommended learning priorities

I would prioritize these concepts in this order:

1. Advantage function: Understand why \(Q(s,a)-V(s)\) is a better policy-learning signal.
2. Bellman equation: Understand why future return can be decomposed into immediate reward plus discounted future value.
3. TD learning: Understand bootstrapping and its bias-variance implications.
4. GAE: Be able to derive the relationship between n-step returns and exponentially weighted TD residuals.
5. PPO: Understand how GAE fits into the complete policy-optimization algorithm.
6. Off-policy Actor-Critic: Understand why replay buffers require a different treatment of historical actions.
7. Reparameterization: Understand how gradients can flow through stochastic continuous actions.
8. SAC: Understand how Q-learning, entropy regularization, and Actor-Critic combine.

The single most important insight from Lecture 6:

Actor-Critic is not simply an architecture containing two neural networks. It is a framework that combines policy optimization with value estimation. Its major practical improvements come from finding better ways to estimate the advantage and better ways to optimize the policy.

That is the foundation connecting REINFORCE, A3C, GAE, PPO, and SAC.

*Source: UC Berkeley CS 285/185, Sergey Levine, Actor-Critic, lec-6.pdf, 33 pages. The tutorial follows the lecture's five-part structure. The PyTorch examples and RLHF connection are explanatory extensions; they are not presented as code or topics explicitly developed in the slides.*&#x20;

lec-6[1].pdf
