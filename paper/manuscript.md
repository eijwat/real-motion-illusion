---
title: "Connectome-constrained networks that report real motion more accurately show larger illusory motion in static patterns"
author:
  - "Eiji Watanabe"
  - "Laboratory of Neurophysiology, National Institute for Basic Biology, Okazaki, Japan"
  - "eijwat@gmail.com ⋅ ORCID 0000-0001-9089-8122"
date: "1 January 2027"
lang: en
---

## Abstract

Some static patterns, such as the Rotating Snakes, appear to move. This illusory motion is often regarded as an error of motion detection. On the simplest reading of this view, individuals that report real motion more accurately should show a weaker illusion. We tested this expectation in FlyVis, a neural network whose wiring follows the connectome of the fly visual system. We studied 130 networks that share the same wiring and the same task but were trained separately. For each network we measured 79 functional indices, mainly with real motion, and the magnitude of the rotational response to a static snake pattern. The result was the opposite of the expectation. Networks that reported the direction of real motion more accurately showed larger illusory motion (rank correlation 0.68, 95% confidence interval 0.55 to 0.77). We found the relation with a first version of the illusion in 90 networks, and it met a criterion fixed in advance in 40 further networks (0.57). Almost all networks reported the correct direction on average. The accurate networks were those that reported it uniformly across the visual field, and their responses to the snake were also more consistent around the ring. The illusion was also larger in networks with a high gain for slow real motion, but this did not account for the relation (partial correlation 0.53). The relation was weaker for a static control, chosen later in the study, in which every second unit of the pattern was reversed (0.23). In these networks, therefore, a large illusory response is not a sign of poor motion detection. It goes together with accurate and uniform reports of real motion.

**Keywords:** motion illusion, Rotating Snakes, connectome, *Drosophila*, optic flow, individual differences

## 1. Introduction

Some patterns appear to move although nothing in them moves. In illusions of the Fraser–Wilcox type, of which the Rotating Snakes is the best-known example, steps of luminance are repeated in an asymmetric order, and the order sets the direction of the perceived motion (Kitaoka & Ashida 2003; Conway et al. 2005; Backus & Oruç 2005). Because the image is static, the response is easily seen as an error, or as a by-product, of motion detection. Indeed, an array of standard motion detectors followed by a nonlinearity is enough to produce a response to the Rotating Snakes (Bach & Atala-Gérard 2020).

Flies respond to such patterns as well. *Drosophila* turn in response to static illusion patterns, and this behavior depends on the direction-selective neurons T4 and T5 (Agrochao et al. 2020). The wiring of the fly visual system is known cell type by cell type, so in the fly an illusion can be studied at the level of the circuit.

FlyVis is a network that has the wiring of the fly optic lobe and is trained to estimate optic flow from movies (Lappalainen et al. 2024). We reported previously that FlyVis gives systematic responses to static illusion patterns, that these responses appear through training, and that their size differs between networks (Watanabe 2026). Networks trained to predict video frames also show illusory motion (Watanabe et al. 2018), and the outcome differs from one training run to the next (Kirubeswaran & Storrs 2023).

It is not known why the illusion is large in one network and small in another. If the size of the illusion reflects how poorly a network detects motion, networks that report real motion accurately should show a small illusion. If instead the illusion is tied to the mechanism that makes accurate reports possible, those networks could show a large one.

Many networks with the same wiring make it possible to separate these two cases. We treated 130 separately trained FlyVis networks as individuals and asked how the illusion is related to function. We did not assume in advance which function matters. We compared 79 indices, and then tested the relation that we found in 40 networks that had not been examined.

## 2. Methods

### 2.1 Networks

We used FlyVis version 1.2.0. Each network has 65 cell types and 45,669 cells, and its visual field is covered by 721 points on a hexagonal lattice. All 130 networks have the same wiring (Table 1).

| Group | Number | Origin |
|:---|:---|:---|
| Published | 50 | Trained networks distributed with FlyVis |
| Trained-1 | 40 | Trained in this study |
| Trained-2 | 40 | Trained in this study and set aside for confirmation |

: **Table 1.** The networks.

We trained the 80 new networks with the published settings and changed only the random seed. The initial parameter values were the same in all 80 networks. The seed therefore changed only the order and augmentation of the training movies and the noise during training. Training was stopped after 100,092 iterations; the learning-rate schedule was left as published, for 250,000 iterations. Eight further networks (seeds 1000–1003 and 1040–1043) were used only to choose the length of training and were not analyzed here. All 80 runs finished without divergence, and none of the 80 networks was excluded. The training movies were rendered scenes from the Sintel data set. No illusion pattern was used for training or for any adjustment of the networks.

### 2.2 Static patterns

The static patterns were disks of 382 × 382 pixels with equal sectors arranged in a ring (Figure 1).

- **Snake:** a unit of four sectors with luminances 0, 64, 255, and 192 (on a scale from 0 to 255), repeated 12 times clockwise.
- **Mirror:** the same units in the reverse order.
- **Static control:** snake units and mirror units in alternation. Each unit is the same as in the snake or in the mirror, but the direction of the order reverses every 30°, so the ring as a whole has no consistent direction. Where two units meet, two sectors of the same luminance lie side by side (black next to black, or light gray next to light gray). The control therefore has some sectors of double width and lacks the borders between light gray and black that the snake has between its units.

Each pattern was shown at three starting angles (0°, 20°, and 40°; for the snake and the mirror, 40° is equivalent to 10°), and the responses were averaged.

![**Figure 1.** The static patterns. Left: snake. Center: mirror. Right: static control, in which every second four-sector unit is reversed.](../figures/figure1.png){width=95%}

### 2.3 Illusion magnitude

Each network first settled for 1 s on the first frame. The pattern was then shown for 12 frames (240 ms), and the optic flow decoded by the network was averaged over the last 6 frames. At each lattice point we took the component of the flow along the ring, and we averaged it over the area of the ring. We call this value the rotational response. The response to the mirror was subtracted from the response to the snake, the difference was divided by two, and the result was averaged over the three starting angles. The absolute value is the **illusion magnitude**, in the units of the decoded flow. Its median was about 2.4% of the decoded speed of real motion at speed 4. The subtraction removes any response that does not depend on the order of the sectors.

For the static control, the flow along the ring was multiplied by the direction of each unit (+1 for snake units, −1 for mirror units) and averaged. We used its absolute value. This value measures the response that follows the local order of the sectors. The control removes the consistent order around the ring, not the local responses.

The direction of the illusory response in FlyVis has been reported to be opposite to human perception (Watanabe 2026). We therefore related function to the magnitude only. We describe the direction in Section 3.2.

### 2.4 Real motion and functional indices

We used 27 conditions with six movies each to measure the functions of the networks. As examples of real motion we used random cloud-like patterns, which were made by blurring random noise with a Gaussian filter (Figure 2; Supplementary Movies 1 and 2). The standard deviation of the filter was 14 pixels for the standard pattern, 6 pixels for the fine pattern, and 28 pixels for the coarse pattern. In most conditions the whole pattern moved at a constant speed in one of six directions, 60° apart. In this paper, **real motion** means such movement in the stimulus itself, in contrast to illusory motion.

The conditions were seven speeds, four contrasts, two mean luminances, two pattern scales, slow motion at low contrast, rotation, expansion and contraction, motion in a small patch, a moving bright edge, a moving dark edge, reverse-phi motion, motion that turned back, two noise levels, flicker, and a stationary pattern. Speed is given in pixels per frame of 20 ms; neighboring lattice points are 13 pixels apart. Each movie had 32 frames (640 ms). The decoded flow was averaged from the 13th frame to the end, or over the last 6 frames when the motion turned back.

![**Figure 2.** Examples of real motion. **A.** The standard pattern moving at speed 2 (2 pixels per frame). Top: frames of the movie. Bottom: the luminance given to the 721 lattice points of the network at the same times. The blue circle marks the first position of one point of the pattern, and the arrow shows its displacement. **B.** Other conditions. The arrows show the direction of motion and were not part of the movies.](../figures/figure2.png){width=100%}

For the 25 conditions with motion we computed two indices. Here $\mathbf{f}_i$ is the decoded flow at lattice point $i$, and $\mathbf{g}_i$ is the true flow:

$$
\text{direction accuracy}=\frac{\sum_i \mathbf{f}_i\cdot\mathbf{g}_i}{\sqrt{\sum_i|\mathbf{f}_i|^2\;\sum_i|\mathbf{g}_i|^2}},
\qquad
\text{response gain}=\frac{\sum_i \mathbf{f}_i\cdot\mathbf{g}_i}{\sum_i|\mathbf{g}_i|^2}.
$$

Direction accuracy is 1 when the decoded flow has the correct direction and a uniform size at every point. A correct average direction is not enough: the index is high only when the response is also uniform across the visual field.

For flicker and for the stationary pattern the true flow is zero. For these we computed the mean size of the decoded flow, which we call the false response. We added the ratio of each gain and each false response to the gain at speed 4, and the validation error of the training task. This gave 79 indices. (The published networks are numbered in order of their validation error, and we used this number in place of the error.)

### 2.5 Analysis

The analysis had two stages.

**Stage 1: exploration and confirmation.** The first measure of the illusion used disks with three luminances (black, gray, and white, repeated 24 times; the gray was 48 or 207). A dark gray and a light gray give responses in opposite directions (Watanabe 2026). We therefore took the difference between the rotational responses to the two disks (each corrected with its mirror), divided it by two, and used the absolute value. We compared the 79 indices in the Published and Trained-1 groups. To allow for the choice among many indices, we shuffled the networks 10,000 times and compared the strongest correlation with the strongest correlation in the shuffled data. We then fixed the index, the measurement, and the criterion (support if the rank correlation is at least 0.31, no support if it is 0 or less, undecided in between). The criterion was recorded on 28 December 2026, before the measurements in Trained-2, which were completed on 30 December. The record is in the version history of the original project; there was no public preregistration. With these fixed, we tested the relation once in Trained-2, for which neither the illusion nor the functions had been examined.

**Stage 2: four-luminance snake and static control.** We measured the illusion again with the four-luminance snake and added the static control. The control was designed after the results of Stage 1 were known (Section 4.3). We chose the index with the strongest mean correlation in two groups and tested it in the third, and we did this for each of the three groups. For correlations across all 130 networks, values were converted to ranks within each group before pooling. Partial correlations were computed from the same ranks. Confidence intervals are 95% bootstrap intervals from resampling networks. Stage 2 was carried out after all 130 networks had been used in Stage 1.

All correlations are Spearman rank correlations.

### 2.6 Analysis of T4 and T5 cells

To ask whether the relation arises only in the decoder, we estimated the flow at each lattice point directly from the responses of the eight T4 and T5 cell types with a linear read-out. The weights were fitted for each network with the movies at speed 4. They were then applied to the movies at speed 2 and to the three-luminance disks. Two earlier versions of this read-out did not recover the direction of real motion and were not used. The final version met a requirement set in advance, a median agreement with the true direction of at least 0.8, in all three groups.

### 2.7 Integration step

FlyVis is normally run with a time step of 20 ms. To check that the result does not depend on this step, we computed the illusion magnitude and the direction accuracy (mean of speeds 2 and 4) again for all 130 networks with a step of 5 ms.

## 3. Results

### 3.1 Of 79 indices, direction accuracy for real motion was most strongly related to the illusion

In Stage 1, the same index had the strongest correlation in both the Published and the Trained-1 groups: **direction accuracy** for real motion at a slow speed (speed 2). The correlations were 0.72 [0.52, 0.85] in the Published group and 0.58 [0.26, 0.83] in Trained-1. They are unlikely to result from the choice among 79 indices (permutation test on the strongest correlation, p < 0.001 in the Published group and p = 0.005 in Trained-1).

We then tested this index in Trained-2, with the criterion fixed. The correlation was **0.57 [0.29, 0.75]**, above the criterion of 0.31. It was 0.52 after the validation error was partialled out.

### 3.2 The relation held for the four-luminance snake in all three groups

In most networks, but not in all, the illusory response was opposite to human perception. For the snake, 120 of the 130 networks reported rotation opposite to the human percept (45 of 50, 38 of 40, and 37 of 40 in the three groups), and 10 reported rotation in the same direction as humans. Nine of these 10 were in the lowest quarter of their group for direction accuracy (open circles in Figure 3).

The illusion magnitude, which ignores direction, was correlated with direction accuracy at speed 2 in the Published group (0.75 [0.55, 0.87]), in Trained-1 (0.66 [0.43, 0.81]), and in Trained-2 (0.62 [0.38, 0.78]) (Figure 3, top). Among the 79 indices, direction accuracy at speed 2 ranked first, third, and second in the three groups. When only the 120 networks with the opposite direction were included, the correlations were 0.68, 0.62, and 0.61.

When the index was chosen in two groups and tested in the third, an index of direction accuracy was chosen each time, and the relation was found each time (Figure 4; Table S1).

![**Figure 3.** Direction accuracy for real motion (speed 2) and responses to static patterns. Each point is one network. Top: illusion magnitude for the snake. Bottom: response to the static control. Open circles are the 10 networks whose illusory response had the same direction as human perception. One network of the Published group (accuracy −0.01) lies outside the plotted range but is included in the correlations.](../figures/figure3.png){width=100%}

![**Figure 4.** Indices chosen in two groups and tested in the third. Blue circles: correlation with the illusion magnitude. Orange diamonds: correlation with the response to the static control. Bars are 95% confidence intervals.](../figures/figure4.png){width=95%}

### 3.3 The relation was weaker for the static control

Across all 130 networks, the correlation between direction accuracy at speed 2 and the illusion magnitude was **0.68 [0.55, 0.77]**. For the static control it was 0.23 [0.05, 0.40]. The difference was 0.45 [0.27, 0.62] (Figure 3 and the top row of Figure 5). The control did not abolish the response: its median magnitude was 0.041, 0.051, and 0.058 in the Published, Trained-1, and Trained-2 groups, compared with 0.045, 0.061, and 0.066 for the snake. What was weaker was the relation to direction accuracy. The snake and the static control contain the same luminances over the same areas, and each unit is the same. They differ in the consistent order around the ring and in the borders between units (Section 2.2).

### 3.4 Strong responses or frequent errors did not account for the relation

We next asked whether the relation could be explained by a general strength of the responses or by a tendency to make errors (Figure 5; Tables S2 and S3).

The response gain was related to the illusion for slow real motion. The correlations were 0.55, 0.57, 0.57, and 0.44 at speeds 0.25, 0.5, 1, and 2. They were lower at speeds 4 and 8 (0.11 and 0.17) and rose again at speed 16 (0.40). A strong response to slow motion therefore goes together with a large illusion, as may be expected for a static pattern. However, it did not account for the relation with direction accuracy: with the gain at speed 1 partialled out, the correlation between direction accuracy and the illusion was still 0.53.

The false response to flicker was not clearly related to the illusion (0.16 [−0.02, 0.33]). The false response to the stationary pattern had a weak correlation with the illusion (0.27), and its correlation with the static control was about the same (0.26). A tendency to report motion where there is none does not explain the differences in the illusion.

Direction accuracy was correlated with the illusion for a fine pattern, with noise, for motion that turned back, and for rotation (0.55 to 0.63). The relation was not present for every stimulus: it was weaker for a single bright edge (0.32), absent for a single dark edge (−0.12), and slightly negative for reverse-phi motion (−0.25). The indices in Figure 5 are examples; Table S3 lists all 79.

Networks that performed the training task better also had a somewhat larger illusion (correlation with the validation error, −0.35 [−0.49, −0.18]; for the Published group the rank of the error was used). With the validation error partialled out, the correlation between direction accuracy and the illusion was 0.63.

![**Figure 5.** Correlations of selected indices with the illusion magnitude (blue circles) and with the response to the static control (orange diamonds) across 130 networks. Bars are 95% confidence intervals.](../figures/figure5.png){width=100%}

### 3.5 What mattered was uniformity across the visual field

Direction accuracy depends on the direction of the average flow and on the uniformity of the flow across the field. We first separated these components in Trained-2, with the Stage 1 measure of the illusion. The accuracy of the direction averaged over the whole field was not clearly related to the illusion (0.20, p = 0.22). The uniformity of the decoded flow across the field was (0.53, p < 0.001). The four-luminance snake gave the same picture across all 130 networks: the correlation with the illusion was 0.66 [0.53, 0.74] for uniformity and 0.23 [0.03, 0.40] for the average direction. Uniformity and direction accuracy were nearly the same measure (correlation 0.94), because almost all networks reported the correct direction on average (median cosine with the true direction, 0.96 to 0.97). What differed was **whether they reported it equally well everywhere in the visual field**.

The illusion can be separated in a similar way. The illusion magnitude is the product of the mean local size of the response and its consistency around the ring. Direction accuracy was correlated with the consistency (0.70 [0.59, 0.78]) and with the local size (0.53 [0.37, 0.66]). With the consistency partialled out, little of the correlation with the local size remained (0.10), whereas the correlation with the consistency remained when the local size was partialled out (0.55). Networks that respond uniformly to real motion thus also respond consistently around the snake.

### 3.6 The relation was also present in T4 and T5 cells

When the flow was estimated from T4 and T5 cells without the decoder, the uniformity of the estimated flow for real motion was correlated with the size of the rotational response to the three-luminance disks estimated from the same cells (0.56, 0.48, and 0.35 in the Published, Trained-1, and Trained-2 groups). In Trained-2 this was tested once, with the criterion fixed in advance. The relation thus does not arise in the decoder alone. The uniformity in the cells was more weakly correlated with the illusion magnitude after the decoder (0.41, 0.24, and 0.17).

### 3.7 The result did not depend on the time step

With a time step of 5 ms, the correlation between the illusion magnitude and direction accuracy was 0.63 [0.51, 0.73], compared with 0.63 [0.51, 0.73] at 20 ms. (These values differ slightly from those in Section 3.3 because accuracy was averaged over speeds 2 and 4.)

## 4. Discussion

### 4.1 A large illusion is not a sign of poor motion detection

Among 130 networks with the same wiring, those that reported the direction of real motion more accurately showed larger illusory motion in a static snake pattern. If the illusion measured how badly a network detects motion, the correlation would be negative. It was positive in all three groups.

This suggests a different way to look at the illusion. In the usual view, a static picture appears to move because the mechanism that sees motion makes an error. We propose that **the size of the illusion can also indicate how well the same mechanism works**. The answer to the individual picture is still wrong. Yet the wrong answer is larger, and more consistent around the ring, in networks that report real motion well.

The property that links the two is uniformity. The networks with a large illusion were those that reported the direction of real motion correctly throughout the visual field. A network that applies the same computation everywhere will report real motion uniformly. It will also give the same wrong answer everywhere on a pattern that repeats around a ring, and these answers then add up to a large rotation. A by-product account of the illusion (Bach & Atala-Gérard 2020) is compatible with this result. The view that does not fit is that the size of the illusion measures how poorly motion is detected.

### 4.2 Relation to earlier work

Our earlier report on FlyVis showed that illusory responses appear through training and differ in direction and size between networks (Watanabe 2026). That report also found that the differences between the 50 published networks were not explained by how well they solved the training task: the correlation between the task error and the size of the illusory response was −0.22 and was not significant after correction. The present results agree with a weak relation of this kind (−0.35 [−0.49, −0.18] for the validation error in 130 networks). They add that a direct measure of the response to controlled real motion, direction accuracy, is related to the illusion much more strongly.

In networks trained to predict video frames, better prediction went with slightly less illusory motion (Kirubeswaran & Storrs 2023). That comparison used prediction performance, not the accuracy of reported motion direction. In a comparison of networks with different architectures, many networks that report real rotation correctly do not respond to the Rotating Snakes (Rosario et al. 2026). Our result concerns individuals that share one architecture, which is a different question.

In humans, the strength of a Fraser–Wilcox illusion was not related to motion sensitivity and was weakly related to contrast discrimination (He et al. 2020). In that study the illusion pattern itself was rotated to measure sensitivity, and the strength of the illusion was the speed needed to cancel it. We measured the accuracy of responses to patterns without an illusion and, separately, the size of the response to a static pattern. Because the measurements differ, the two results cannot be compared directly.

### 4.3 Scope of the results

The results are correlations among networks that share their wiring and their task. They do not show that accuracy causes the illusion, or the reverse. Three further points define their scope.

First, much of the relation comes from the consistency of responses over wide areas (Section 3.5). Both direction accuracy and the illusion magnitude, which is averaged over the ring, tend to be large in networks whose responses are consistent across the field. As a further test, we exchanged the local response sizes among networks while keeping the consistency of each network. (For this test, the control was corrected with a copy shifted by one unit, as the snake is corrected with its mirror.) This reproduced 83%, 75%, and 69% of the difference between the snake and the static control in the three groups. The control also differs from the snake in the borders between its units. We therefore do not claim that the relation is specific to the snake pattern.

Second, networks with low accuracy contribute to the relation. Without the lowest quarter of each group, the pooled correlation was 0.51 [0.33, 0.65]. It stayed at 0.74 [0.53, 0.87] in the Published group but fell to 0.40 [0.06, 0.66] in Trained-1 and 0.35 [−0.04, 0.66] in Trained-2, where the interval includes zero. In Stage 1, among the 20 networks of Trained-2 with the lowest validation error, the correlation was 0.34 and did not reach the criterion set in advance for this subset (0.44).

Third, we changed the control pattern during the study. The first control was a set of disks with the sectors in random order. In Trained-2, the mean response to 10 such disks was also correlated with direction accuracy (0.40), and the difference from the ordered disk was not clear (95% confidence interval −0.10 to 0.43). Among 31 disks (the ordered one and 30 random orders), the ordered disk had the fourth strongest correlation. However, these disks contain fragments of the sequences that produce illusory motion, and they appeared to move when the author looked at them. We judged that they are not a static control and replaced them with the control used here. A separate question fixed in advance, whether the response to the new control is itself related to direction accuracy, was undecided in every group (0.28, 0.21, and 0.18). The comparison with the static control should therefore be read as an analysis chosen after the first results, not as a planned test.

### 4.4 Conclusion

In 130 networks based on the connectome of the fly visual system, networks that reported real motion more accurately showed larger illusory motion in a static snake pattern. The accurate networks were mainly those that responded uniformly across the visual field, and their responses to the snake were consistent in the same way. The illusion and the ability to report real motion were not opposed; they increased together. This leads to a testable hypothesis: the same relation holds among individual flies and among individual humans. Because most of the networks gave an illusory response opposite in direction to human perception, the hypothesis concerns the size of the illusion and not its direction. Testing it is a task for future work.

## Data and code availability

The measurements for all 130 networks, the 80 networks trained in this study, and all code for the stimuli, the training, the analysis, and the figures are available at https://github.com/eijwat/real-motion-illusion and are archived at Zenodo (https://doi.org/10.5281/zenodo.25818848; this DOI resolves to the latest archived version). The published networks are distributed with FlyVis (https://github.com/TuragaLab/flyvis).

## Acknowledgments

This work was supported by the Ministry of Education, Culture, Sports, Science and Technology (MEXT), Japan, through SPReAD (Supporting Pioneering Research through AI for 1,000 Discovery challenges), and by the Japan Society for the Promotion of Science (JSPS) through KAKENHI Grants-in-Aid for Scientific Research (B) and (C).

Claude (Anthropic) was used to run the analyses, to write the code, and to draft the manuscript. The author is responsible for the content.

## Supplementary material

| Group tested | Index chosen in the other two groups | Illusion | Static control |
|:---|:---|:---|:---|
| Published | Direction accuracy, speed 2 | 0.75 [0.55, 0.87] | 0.28 [−0.03, 0.55] |
| Trained-1 | Direction accuracy, fine pattern | 0.50 [0.23, 0.71] | 0.21 [−0.15, 0.52] |
| Trained-2 | Direction accuracy, speed 2 | 0.62 [0.38, 0.78] | 0.18 [−0.16, 0.49] |

: **Table S1.** Rank correlations in the held-out group, with 95% confidence intervals.

| Index | Illusion | Static control |
|:---|:---|:---|
| Direction accuracy, speed 2 | 0.68 [0.55, 0.77] | 0.23 [0.05, 0.40] |
| Direction accuracy, fine pattern | 0.63 [0.50, 0.73] | 0.21 [0.02, 0.37] |
| Direction accuracy, with noise | 0.60 [0.45, 0.69] | 0.15 [−0.03, 0.32] |
| Direction accuracy, turning back | 0.60 [0.45, 0.70] | 0.24 [0.07, 0.41] |
| Direction accuracy, rotation | 0.55 [0.40, 0.66] | 0.20 [0.01, 0.37] |
| Response gain, speed 1 | 0.57 [0.42, 0.69] | 0.30 [0.12, 0.47] |
| Response gain, speed 4 | 0.11 [−0.06, 0.29] | 0.08 [−0.11, 0.26] |
| False response, stationary pattern | 0.27 [0.09, 0.44] | 0.26 [0.08, 0.42] |
| False response, flicker | 0.16 [−0.02, 0.33] | 0.04 [−0.14, 0.21] |

: **Table S2.** Rank correlations across 130 networks, with 95% confidence intervals.

**Table S3.** The correlations of all 79 indices with the illusion and with the static control are given in `results/all_indices.csv`.

**Supplementary Movie 1** (`figures/movie1_real_motion.gif`). Real motion at speed 2. Left: the movie. Right: the input to the network.

**Supplementary Movie 2** (`figures/movie2_conditions.gif`). Eight real-motion conditions. Both movies are played at one fifth of the real speed.

## References

- Agrochao M, Tanaka R, Salazar-Gatzimas E, Clark DA (2020) Mechanism for analogous illusory motion perception in flies and humans. *PNAS* 117(37): 23044–23053. https://doi.org/10.1073/pnas.2002937117
- Bach M, Atala-Gérard L (2020) The Rotating Snakes illusion is a straightforward consequence of nonlinearity in arrays of standard motion detectors. *i-Perception* 11(5). https://doi.org/10.1177/2041669520958025
- Backus BT, Oruç İ (2005) Illusory motion from change over time in the response to contrast and luminance. *Journal of Vision* 5(11): 1055–1069. https://doi.org/10.1167/5.11.10
- Conway BR, Kitaoka A, Yazdanbakhsh A, Pack CC, Livingstone MS (2005) Neural basis for a powerful static motion illusion. *Journal of Neuroscience* 25(23): 5651–5656. https://doi.org/10.1523/JNEUROSCI.1084-05.2005
- He C, Nguyen BN, Chan YM, McKendrick AM (2020) Illusory motion perception is associated with contrast discrimination but not motion sensitivity, self-reported visual discomfort, or migraine status. *Investigative Ophthalmology & Visual Science* 61(8): 43. https://doi.org/10.1167/iovs.61.8.43
- Kirubeswaran OR, Storrs KR (2023) Inconsistent illusory motion in predictive coding deep neural networks. *Vision Research* 206: 108195. https://doi.org/10.1016/j.visres.2023.108195
- Kitaoka A, Ashida H (2003) Phenomenal characteristics of the peripheral drift illusion. *VISION* 15(4): 261–262. https://doi.org/10.24636/vision.15.4_261
- Lappalainen JK, Tschopp FD, Prakhya S, McGill M, Nern A, Shinomiya K, Takemura S, Gruntman E, Macke JH, Turaga SC (2024) Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634: 1132–1140. https://doi.org/10.1038/s41586-024-07939-3
- Rosario IE, Cheng FL, Sun Z, Kriegeskorte N (2026) Do vision models perceive illusory motion in static images like humans? arXiv: 2604.09853. https://arxiv.org/abs/2604.09853
- Watanabe E (2026) Illusory-motion signals emerge in a connectome-constrained model of the fly visual system trained on optic flow. arXiv: 2612.02908. https://arxiv.org/abs/2612.02908
- Watanabe E, Kitaoka A, Sakamoto K, Yasugi M, Tanaka K (2018) Illusory motion reproduced by deep neural networks trained for prediction. *Frontiers in Psychology* 9: 345. https://doi.org/10.3389/fpsyg.2018.00345
