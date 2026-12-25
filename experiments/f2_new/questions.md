# F2: questions on the description, and the answers

2026-12-25. The questions were written after reading `f2-description.md` and the ten game files, before any code. The answers came from the coordinator. The writer of the new program has not seen the old one.

# Part 1: the questions, as written

One disclosure: my context includes the memory index, with one-line summaries of earlier topics. It says nothing about how this program works, but it does mention "copying a short average" and "weight EMA". That is partly why I ask 19 and 34.

**The files are consistent with section 6.** This holds for all ten:

- 1,160 places (580 per player), 5,580 ends, 33 inputs, 3 actions, payoffs from −1 to 1.
- `before` agrees with the order in `own`. Under uniform play the ends' chances sum to 1.
- Every place has 2 or 3 legal actions, so there are no forced decisions. Every player decides at least once in every game.
- `legal` holds lists of action numbers, not masks.

Each question gives my assumption first, then what else it could mean. **The ones I think matter most are 1, 2, 5, 6, 9, 10, 11, 12, 14, 17 and 24.**

## A. Advantages and value targets

1. **The sequence for the estimation.**
   - Assumed: each player's own decisions form one sequence. The step after a decision is the same player's next decision, and the opponent's moves and chance in between belong to the environment. So delta = V(own next place) − V(this place), and at the last own decision delta = payoff − V(this place). Lambda counts own decisions.
   - Else: one sequence over all decisions of both players, with the sign of V flipped at the opponent's places. Lambda would then count every decision.
2. **Whose view the value takes.**
   - Assumed: the payoff of the player who decides at that place (player 2's payoff = −`value`).
   - Else: always player 1's payoff, with the sign flipped for player 2.
3. **Discount.** Assumed: none (gamma = 1). Payoff only at the end, no reward in between.
4. **Which values and policy go into the advantages.**
   - Assumed: the network's at the start of the pass, computed once and kept for all 32 steps.
   - Else: recomputed before round 2, or before each minibatch.
5. **Value target.**
   - Assumed: advantage (raw, not divided by the spread) + old V, that is the lambda return, fixed for the whole pass.
   - Else: the game's plain payoff.
6. **Is the pull part of the payoffs?**
   - Assumed: no. Advantages and value targets hold only the game's payoffs, and the pull is a separate term in the loss.
   - Else: the pull enters as a reward or penalty, for instance −alpha × log(policy / copy) at each decision, and so reaches advantages, values and spread.
7. **Odd games (arm d).** Assumed: the learner's advantages and value targets come from the game as played, with the odd opponent's actual moves and no correction or weight. Its places then have one V for ordinary and odd games together.

## B. The loss

8. **Policy term.**
   - Assumed: −mean of min(ratio × adv, clip(ratio, 0.8, 1.2) × adv) / spread, with ratio = new probability / probability at the start of the pass.
   - The old probability stays the same through both rounds. Else: refreshed before round 2.
9. **Form of the pull.**
   - Assumed: + alpha × KL(new policy ‖ mixed copy) / spread, summed exactly over the legal actions at each visited place, with the gradient through the new policy only. Its resting point is copy × e^(q / alpha), the same as the exact rule's.
   - Else: the KL the other way round, only the played action's log ratio, or a term inside the advantage (per action, using the old policy), which would then be clipped too.
   - Is the pull outside the clip? Assumed yes.
   - Is there a factor such as ½ or eta on it? Assumed no. I take eta to appear nowhere in the program.
10. **The spread.**
    - Assumed: the standard deviation, so the mean is subtracted for computing the spread but not from the advantages.
    - Else: the root of the mean square, with no mean subtracted.
    - Divided by n or by n − 1? Assumed n. PyTorch's default is n − 1, and the difference is visible in double precision.
11. **What the spread is taken over.**
    - Assumed: one number per pass, over all learning decisions of both players in all games, each decision counting once.
    - Else: per minibatch, per player, or per round.
12. **Guard on the spread.** Assumed: none. Else: spread + 1e-8, or max(spread, some floor). Adding 1e-8 would show in the comparison.
13. **Is anything else divided by the spread?** Assumed: no, the value term is not.
14. **Value term.**
    - Assumed: 0.5 × mean of (V − target)², with no second ½. Else: 0.5 × ½ × (V − target)².
    - No clipping of the value, no Huber loss.
15. **What "mean" is over.**
    - Assumed: for all three terms, the sum over the learning decisions in the minibatch divided by their number, so the divisor varies from minibatch to minibatch. Both players are in one pool.
    - Else: divided by the number of games, a mean per player and then over players, or a fixed divisor.
    - In arm d the odd player's decisions are assumed absent from the divisor too.
16. **Anything not mentioned.** Assumed absent: entropy bonus, early stopping on KL, weight decay, dropout, normalisation layers, shortcuts, scaling of payoffs or values.

## C. The copy and the share

17. **When and what exactly.**
    - Assumed: passes count from 1. After the learning of pass k, if k is a multiple of `every`, the policy of the new weights becomes the copy and is used from pass k + 1 on.
    - Else: the policy that played in pass k, or a copy made before the learning.
18. **Before the first copy.** Assumed: the pull to uniform play over the legal actions is on from pass 1 at full strength. Else: no pull until the first copy.
19. **Is the copy the policy at that moment?** Assumed: yes, not an average over passes or weights.
20. **Mixing.**
    - Assumed: in probabilities, 0.95 × copy + 0.05 / (number of legal actions), and in general (1 − share) × copy + share × uniform.
    - The stored copy itself stays unmixed. Play never uses the share.
21. **Without a share (arm c).** Assumed: log(copy) directly from the network's log-softmax, with no floor. Else: a floor such as 1e-8 or 1e-12 on the probabilities.

## D. Network and optimizer

22. **GELU.** Assumed: the exact one, with the error function. Else: the tanh approximation. This changes every number.
23. **Masking.** Assumed: illegal logits are left out of the softmax (minus infinity), giving probability exactly 0 and no gradient. Else: a large negative number.
24. **Adam's constants.**
    - Assumed: beta 0.9 and 0.999, with bias correction, epsilon 1e-8 added outside the root. Else: epsilon 1e-5, common in PPO.
    - The state starts at zero, also in `replay`. It carries on over rounds, passes and copies, and is never reset.
25. **Limiting the gradient.**
    - Assumed: one 2-norm over all weights together, policy and value, before Adam. If norm > 1, multiply by 1 / norm.
    - Else: PyTorch's form, min(1, 1 / (norm + 1e-6)). That would show in the comparison.
26. **Learning rate.**
    - Assumed: constant within a pass. In pass k of P it is `rate` × (1 − (1 − `end`) × (k − 1) / (P − 1)), so full in pass 1 and exactly a tenth in pass P.
    - Else: (k − 1) / P or k / P, or falling with every step.
    - If P = 1: assumed `rate`.
27. **Starting weights (`train` only).**
    - Assumed: PyTorch's default for linear layers. All weights and biases are uniform in ±1 / √(inputs of the layer). For W3 that is ±1/8, over one common 64 × 4 layer.
    - Else: orthogonal, normal, or biases at zero. If orthogonal, with which gain per layer?
28. **"A hundredth of its usual size".**
    - Assumed: the three policy columns of W3 and their three entries of b3 are multiplied by 0.01. The value column and its bias keep the usual size.
    - Else: only the weights are scaled and the bias stays or is zero, or the value column is scaled too.

## E. `replay`

29. **`games.i32`.**
    - Assumed: each round is read from its own rows. The minibatch numbers, and perhaps the order, differ between the rounds.
    - Within a round the steps go 0, 1, …, 15. The order of games within a minibatch doesn't matter.
    - The spread is taken once per pass, from round 1's rows. Round 2 holds the same games.
30. **`passes` in `task.json`.** Assumed: both the number of passes in the file and the P of the learning-rate line. Else: the line belongs to a longer run and only its beginning is replayed.
31. **`new-steps.json`.**
    - Assumed: `{"loss": [...], "norm": [...], "spread": [...]}`, loss and norm as flat lists of passes × 32 in order, spread one per pass.
    - The loss is the whole loss (policy + 0.5 × value + pull, with the divisions), before the step. Are other key names or a nested shape expected, or the terms separately?
32. **Single precision as an option.** Assumed: everything in single precision, including the advantages and spread, with the weights still written as doubles. Is it needed for the comparison, or only for speed?

## F. `train`

33. **Precision of whole runs.** Assumed: double. Did the old runs use single? It shouldn't matter statistically, but it affects speed.
34. **Which policy is kept.** Assumed: the network's own policy after the learning of that pass, without share or odd mixing, and no average. That gives 14 per run: ten hundreds plus 460, 480, 960 and 980.
35. **Drawing the games.** Assumed: independent draws, chance included, afresh every pass. For each kind of game I'd draw the end directly from its exact distribution. Else: chance deals spread evenly.
36. **Dividing the games among minibatches.** 49,880 / 16 = 3,117.5, so it doesn't come out even.
    - Assumed: a random split, new for each round, with 8 minibatches of 3,117 games and 8 of 3,118 and no game left out.
    - For arm d each kind is split that way separately: 37,410 / 16 = 2,338.1 and 6,235 / 16 = 389.7. Where do the extra games go? Assumed: the larger parts spread so that the minibatches differ by as little as possible.
    - Else: equal minibatches with a remainder dropped, or a short last one.
37. **The odd player.** Assumed: odd for the whole game, with a fresh independent draw from 0.5 × policy + 0.5 × uniform at every decision. Else: one coin per game or per decision that decides which of the two plays. Per decision it gives the same distribution, per game it doesn't.
38. **Number of games.** Assumed: 49,880 for all games and arms (it is 43 × 1,160, and all ten files have 1,160 places).
39. **Size of step 2 and file names.**
    - Which games, which arms, how many seeds?
    - One STEM per game and arm with all seeds in it? What should STEM look like?
    - In `index`, assumed: seeds in rising order, within each seed the passes in rising order, counted from 1.
    - `infosets` = the number 1,160, `game` = the text of the file's `game` key.

# Part 2: the answers, as received

**As you assumed, in every point that I don't name below.** That holds for 1 to 11, 13 to 22, 24, 26 to 30, 34, 35, 37 and 38 without exception.

**Different from your assumption, or worth a word**

- **12. Guard on the spread:** yes, spread + 1e-8.
- **25. Limiting the gradient:** the form with the small number, min(1, 1 / (norm + 1e-6)), one norm over all weights together.
- **23. Masking:** a large negative number before the softmax. It comes to the same as yours (probability 0, no gradient). Do it your way.
- **31. `new-steps.json`:** your three keys, and please the three terms separately too (`gain`, `pull`, `value`, each as it enters the loss). The other program may leave out a constant in the value term, so losses are compared term by term, or by their gradients.
- **32. Single precision** is only for a side comparison. Everything single, weights written as doubles. An option, not needed first.
- **33. Whole runs:** the old ones were in single precision. Take what is faster for you and say which.
- **36. Minibatches:** a random split, new for each round, no game left out. In arm d each kind is split separately, each into parts that differ by at most one game. Which minibatch gets the extra games doesn't matter.
- **39. Step 2:** all ten games, arms a, b and d, two seeds, the 14 kept passes. STEM = the number after `signal:seed=` in the game's name, a minus sign and the arm, for example `72685-a`, both seeds in one file, the order as you assumed.
