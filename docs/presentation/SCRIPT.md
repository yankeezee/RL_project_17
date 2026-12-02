# Presentation script (12 minutes)

The words to say for each slide. They are the speaker notes of the deck
(https://claude.ai/artifact/CsdEeZFtjpBd2eXqn1UuB7), copied here to read or print.
Times are estimates at 140 words per minute. Total speaking time is about 9.5
minutes, plus about 2 minutes for the demo videos, transitions and pauses.
Word count: 1371.

## Slide 1. Does prioritized replay oversample observation outages?

*About 30 seconds (71 words)*

Hello. Our project asks a simple question. When an agent loses its observations for a while, does prioritized experience replay spend too many updates on those moments? We test this in ViZDoom, with a Double DQN agent, and with frames removed in bursts. The small strip on the right is how we draw an observation channel in this talk: grey means the agent received the image, red means it was lost.

## Slide 2. When the target disappears, what should the agent replay?

*About 45 seconds (109 words)*

Prioritized experience replay picks the transitions with the largest TD error more often. That is usually good. But when observations are missing, the agent cannot predict well, so the TD error stays high for a reason it cannot learn. Our hypothesis has two parts. First, PER oversamples these outage transitions. Second, a sampler that keeps their natural share should do better on held-out episodes. We also kept the opposite outcome in mind from the start: outage moments can be useful, and then extra replay is fine. Recent work like UPER and ReaPER also questions raw TD error, and our study is a small, controlled test of one cheap rule.

## Slide 3. Hit a moving target with a single rocket

*About 40 seconds (94 words)*

We use the built-in ViZDoom scenario predict_position. The player cannot move, it can only turn and fire, and it has exactly one rocket, so timing and aim are everything. The agent does not see pixels. It gets a short history of target positions read from the game’s object labels, plus its heading, its last action and how old its last position is. Then we inject outages: a two-state Markov channel removes 25 % of observations in bursts. We train with bursts of mean length 4 and test also on longer bursts of length 8.

## Slide 4. Four ways to choose what to replay

*About 40 seconds (95 words)*

We compare four samplers and keep everything else fixed. Uniform replay is the baseline. PER samples in proportion to the TD error. The mixture is half uniform and half PER: it tells us whether any benefit just comes from prioritizing less. Grouped PER is our proposal. Each transition gets a tag, one if an outage touches it. The sampler first keeps each group at its share of the buffer, and only then prioritizes by TD error inside the group. So outage transitions can never take more than their share. It costs one flag per transition.

## Slide 5. One controlled grid, one pre-registered test

*About 45 seconds (101 words)*

The design is a fixed grid. Four samplers, two training regimes, clean and L4 bursts, three training seeds, 300,000 decisions each. That makes 24 runs and 7.2 million decisions, as in the proposal. Every frozen policy is then tested on four conditions with the same 100 held-out seeds, so methods are paired by training seed and by test episode. We fixed one primary comparison in advance: grouped minus PER, trained with L4 bursts, tested on the harder L8 bursts. And we said in advance that support needs two things at once: a positive difference, and evidence that PER really oversamples outages.

## Slide 6. The proposal learner barely learned, so we tuned it once for everyone

*About 45 seconds (108 words)*

The first pilot was a surprise: after 100,000 decisions, all samplers were at the level of a random agent. So before the main runs we had to fix the learner, and we did it carefully. Each check had its rule written down before it ran. The final check was a grid of 12 learner settings. We used only uniform and PER, so the choice cannot favour our method, and we used training seeds that the main runs never touch. The proposal setting was the worst of the twelve. We adopted learning rate 2.5e-4 with a target copy every 250 updates, for every sampler, and kept the 300,000-decision budget.

## Slide 7. 24 runs on Kaggle, one held-out evaluation

*About 30 seconds (73 words)*

A quick word on how we ran it. The 24 runs ran on Kaggle, four samplers in parallel per session, about 27 minutes per run. We kept the full replay log, one line for each of the 73,751 updates, because the allocation measurement adds up every draw. Before any analysis we checked every checkpoint against its config. And the held-out test seeds were used exactly once, in a single evaluation of 10,000 episodes.

## Slide 8. PER oversamples outages by about 11 %

*About 40 seconds (98 words)*

First result: the mechanism. We measured how often each sampler replays outage transitions compared with their share of the buffer at the moment of each draw. PER gives them about 11 % more replay than their share, in all three seeds, and the ratio stays stable from the beginning to the end of training. The mixture sits halfway, as expected. Grouped and uniform are exactly at one. So the first condition of the hypothesis holds: PER does oversample outages. But the size matters: it is 30 % of replays instead of 27 %. That is a small shift.

## Slide 9. Grouped − PER, trained with L4 bursts, tested on L8 bursts

*About 40 seconds (89 words)*

Second result, the one we committed to in advance. After training with L4 bursts and testing on L8 bursts, grouped hits 21.7 % of the time and PER 17.0 %. A difference of almost five points, in the predicted direction. But the 95 % nested bootstrap interval goes from minus 4 to plus 14 points, and one of the three training seeds goes the other way. So, by the rule we wrote before running anything, the performance claim is unresolved. We cannot say that grouping improves the hit rate.

## Slide 10. Grouped is ahead almost everywhere, but only one interval excludes zero

*About 40 seconds (98 words)*

Here is the full picture after burst training. Each row is a paired difference with its interval, and the small ticks are the three training seeds. Grouped is ahead of PER, of the mixture and of uniform in all twelve cells, by three to eight points. But only one interval excludes zero, grouped minus PER on independent losses, and that is a secondary comparison without any correction for testing many cells. The mixture is no better than PER, so the lead of grouped does not come from simply prioritizing less. The pattern is consistent, the evidence is weak.

## Slide 11. Held-out hit rate, L4-burst training

*About 45 seconds (103 words)*

This is the main table. After training with bursts, grouped has the highest hit rate in every test condition, around 22 to 24 %, against 14 to 20 % for the others, and every method is far above the random agent at 7 %. Keep in mind the spread between seeds, about five points, which is why the intervals are wide. One more point that is easy to miss: when we train on clean observations, grouped and PER produce exactly the same network. That is expected, since there is only one group, and it was a useful check that the implementation is correct.

## Slide 12. Allocation, efficiency and hit rate

*About 55 seconds (126 words)*

The proposal promised a joint view, so here it is for burst training. Each row is one method. The big dot is the mean of the three training seeds, the small dots are the seeds and the bar is their range. On the left, how often outage transitions are replayed compared with a fair share: PER is at 1.11, grouped exactly at 1. In the middle, how well each agent learned during training: grouped is highest, but the bars overlap, and we did not pre-register this measure. On the right, the held-out hit rate on L8 bursts: grouped is highest, again with overlapping seeds. And the cost: grouping needs one flag per transition and two priority groups, and in practice it is as fast as PER.

## Slide 13. Same burst, opposite outcomes

*About 45 seconds (104 words)*

To make this concrete, two held-out episodes with L8 bursts. Both agents were trained with L4 bursts, training seed 0. The red banner means the agent received no image, and the strip below shows the whole episode with the moment FIRE is pressed and the moment the rocket leaves. On the left, PER fires blind and misses, while grouped fires just as vision comes back and hits. On the right, the same situation ends the other way. We show both on purpose. In most test episodes the agents fire before any burst, so outages are rarer at decision time than the 25 % suggests.

## Slide 14. A real but small mechanism, an unresolved gain

*About 45 seconds (102 words)*

To conclude. First, the mechanism is real: PER gives outage transitions about 11 % more replay than their share, in every seed. Second, grouping removes that excess by construction, at no measurable cost, and after burst training grouped was ahead in all twelve comparisons. Third, the performance gain is not established: our primary comparison is positive but its interval includes zero. So the hypothesis is neither supported nor refuted. The main limits are one scenario, three training seeds and a learner tuned on a noisy grid. The natural next step is more training seeds. Thank you, we are happy to take questions.

