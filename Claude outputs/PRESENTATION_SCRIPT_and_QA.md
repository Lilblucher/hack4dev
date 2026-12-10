# Presentation script + Q&A defence (Clive Moono, Hack4Dev, Fri 08:30)

## Before you go in
- Sleep at least 4 hours. A rested brain answers questions better than an extra hour of reading.
- Have two things open: `Hack4Dev_Clive_Moono.pptx`, and the 21-slide online deck as backup (its last 4 slides are the screenshot evidence).
- Speak slowly. 5 minutes is enough. Pause after each big number.
- If you don't know an answer, say so honestly (see the end). Never invent a number.

---

## The 5-minute script (about 1 minute per slide)

### Slide 1 · Cover (40 s)
> "Good morning. I'm Clive Moono, BSc Information Technology at Mulungushi University.
> My question: can a satellite tell how old a building is?
> I used 40 summers of Landsat data. I trained a model in Madrid, where every building's age is known, then adapted it to Amsterdam using only a few labelled examples.
> My headline result: with **25 labelled pixels per class**, my method scores **0.669** in Amsterdam. The organisers' baseline gets **0.613 even with 200**."

### Slide 2 · Data and Madrid model (70 s)
> "First, the data. For each pixel and year I keep the first cloud-free photo, and drop hazy ones where blue is above 15,000.
> The labels are the average construction year, cut into four age groups.
>
> My key observation: in some years the **whole city** looks brighter because of haze or a satellite change. That swing was as big as the difference between age groups.
> So for every year I subtract the **city's median brightness that year**. It's like marking an exam against the class average on that day.
>
> Then I describe each pixel's 40 years with 135 numbers. They include the **biggest sudden jump and the year it happened**, which works like a construction detector, and the average of the surrounding area.
>
> The model is LightGBM with class balancing. I tested six models and it was best in Madrid.
> With 5-fold cross-validation repeated 5 times I get **0.698**, against the baseline's 0.628.
> Neighbouring pixels can leak between folds, so I also hide whole 2 km blocks. That stricter test gives **0.619** against 0.579.
> The confusion matrix shows most mistakes are only **one age group off**."

### Slide 3 · Transfer to Amsterdam (70 s)
> "In Amsterdam I combine three 'advisers' and average them:
> one, the organisers' prototype method;
> two, the Madrid model corrected with the few examples (new buildings are 22% of Madrid but only 11% of Amsterdam, so its answers need shifting);
> three, a small, careful model that uses both.
>
> Then my newest idea: **89% of neighbouring Amsterdam pixels are in the same age group**. Whole neighbourhoods were built in one era.
> So each pixel listens to its neighbours: I mix its answer half and half with its neighbours' average, twice. The labelled pixels stay fixed and pull their neighbours towards the right answer.
> With 50 or fewer labels, I also add the model's most confident guesses as extra examples.
>
> The comparison is fair: the baseline and my method use exactly the **same 20 random draws** with seed 42, scored on all other pixels. **No hidden labels are ever used.**"

### Slide 4 · Results (60 s)
> "This is the Jupyter output of my final run. At n = 25, the low-data setting, **0.669** against 0.600. At n = 200, my peak, **0.719**. The average over all n is **0.670** against 0.595.
>
> On the chart, each step to the right doubles the number of examples. That's the log2 scale.
> The orange baseline flattens at about 0.61. My teal line keeps rising.
> The grey dashed line is my method **before** the neighbour step. The gap between grey and teal, about **0.03**, is what listening to neighbours adds.
> The bars show the spread over 20 random draws. At n = 5 the spread is wide, so that gain is less certain."

### Slide 5 · Design decisions (40 s)
> "What worked: the same-year correction, the new features, the three advisers, and the neighbour step.
> What didn't: scaling each city separately, building coverage, and self-training with 200 labels.
> And the model itself barely mattered. Six models were within about 0.01 in Amsterdam. **How you adapt matters more than which model you use.**
> Conclusion: 25 labels per class beat what the baseline reaches with 200. That's 8 times less labelling. Next I'd predict the year as a number, make the neighbour step stop at roads and rivers, and test an African city. Thank you."

---

## The 3 things to remember if your mind goes blank
1. **0.669 at n = 25** beats the baseline's **0.613 at n = 200**.
2. **Random CV 0.698 is optimistic; spatial CV 0.619 is the honest Madrid number.**
3. **The neighbour step uses only predictions and the allowed labels, never hidden answers.**

---

## Q&A defence: the most likely questions

### About the numbers
**Q1. Why is your Madrid score 0.698 in one test and 0.619 in the other? Which is real?**
> "Neighbouring pixels look almost the same. In random cross-validation, a test pixel's neighbour is often in training, which makes the test easier. Spatial-block CV hides whole 2 km blocks, so 0.619 is the more honest number. I report both, and I beat the baseline on both: 0.628 and 0.579."

**Q2. Your Amsterdam score at n = 200 (0.719) is higher than Madrid (0.698). How?**
> "That's not a fair comparison. The Amsterdam number uses the neighbour step and 200 Amsterdam labels per class. The Madrid test has no neighbour smoothing. So I don't claim Amsterdam is easier, just that the adaptation works well."

**Q3. How do you know the +0.03 from smoothing is real and not luck?**
> "Three reasons. It's the same 20 random draws for both methods, so it's a paired comparison. The gain is about three times the spread between draws (std about 0.009 at n = 25). And it appeared at every n and with all three window sizes I tried. I picked the best variant per n on the same draws, which is slightly optimistic, so I describe it as about +0.03, not exact decimals."

**Q4. Why is n = 5 so unstable (±0.042)?**
> "With five examples per class, the result depends heavily on which five you happen to get. One unusual pixel changes a lot. That's why the error bar is wide. My gain there (0.535 to 0.562) is smaller than that spread, so I treat it as uncertain."

**Q5. What does the ± (f1_std) mean?**
> "It's the standard deviation: how much the score moved between repeats. Madrid: across 25 cross-validation folds. Amsterdam: across 20 different random choices of labelled pixels. Small means the result is stable."

**Q6. Why is zero-shot only 0.496?**
> "The Madrid model used directly in Amsterdam faces a different city. Amsterdam is darker in every band, the class mix is different, and even the first age boundary is different (1945 vs 1960). That's why adapting with a few labels lifts it so much: to 0.669 with 25."

**Q7. Explain macro F1. Why not accuracy?**
> "For each age group it combines two things: did I find the pixels of that group, and when I said 'this group', was I right? Then it averages the four groups equally. Accuracy can look good by mostly predicting the common group. Macro F1 gives the rare old buildings equal weight. My accuracy is about 0.70 in Madrid, close to the F1 of 0.698, so I'm not hiding behind one big class."

**Q8. Read your confusion matrix: where does the model struggle?**
> "Rows are the true group, columns the prediction. The diagonal is correct: 0.63, 0.72, 0.68, 0.74. The biggest error is the oldest group predicted as group 2, at 29%. Old buildings are often renovated, and a pixel's label is the average year of several buildings, so pixels near 1960 sit on the boundary. Almost no pixel is off by three groups (2–3%)."

### About the method
**Q9. Isn't the neighbour step cheating?**
> "No. It never sees the hidden answers. It uses the model's own predictions for neighbouring pixels, plus the n labelled pixels the rules allow. The labelled pixels are never scored."

**Q10. What if the hidden test pixels are scattered, with no neighbours?**
> "Then the neighbour step helps less. That's a real limit. My `predict.py` uses the provided Amsterdam data as context, so each test pixel gets its real neighbours. Without that, I'd expect to be closer to the 0.638 version."

**Q11. Why subtract the city's yearly median, not the mean?**
> "The median is robust. A few cloudy or very bright pixels can pull the mean, but they barely move the median."

**Q12. Why LightGBM?**
> "I compared six models with exactly the same inputs: LightGBM, XGBoost, sklearn boosting, Random Forest, Extra Trees and logistic regression. LightGBM was best in Madrid (0.698) and fastest. In Amsterdam all six were within about 0.013, and XGBoost was ahead by only 0.002, which is inside the noise."

**Q13. What is class balancing and why?**
> "Some age groups have more pixels than others. Without balancing, the model learns that guessing the common group is safe. I give rarer groups more weight while training, because the score treats all four groups equally."

**Q14. Why does self-training only help with few labels?**
> "With few labels, the model's most confident guesses add useful extra examples. With 200 real labels it already has enough, and the guesses add some of the model's own mistakes. At n = 200 it was slightly worse (0.714 vs 0.719), so I only use it for n of 50 or less."

**Q15. Why different methods for different n? Isn't that tuning on the test?**
> "Within my evaluation, yes, it's a choice made on the same draws. That's why I only switched when a method beat the plain blend by at least 0.005, and why I call the gain 'about 0.03'. The organisers' hidden test set will be the true independent check."

**Q16. Where does the 89% come from?**
> "I took every pair of neighbouring Amsterdam pixels and checked whether they have the same age group. 89% do. If labels were placed randomly with the same class mix, only about 28% would, so it's about 3 times more than chance."

**Q17. Which feature is most important?**
> (Honest answer.) "I didn't run a formal feature-importance study. I measured importance by experiments instead. Adding the same-year correction and new features took Madrid from 0.63 to 0.66, and adding the neighbourhood took it to 0.70."

### About you
**Q18. Did you write this yourself?**
> (Be honest.) "I used AI tools to help me write and debug code, and to learn the methods. I designed and ran the experiments, chose what to keep using the results, and I can explain every step and number."

**Q19. What would you do with more time?**
> "Predict the construction year as a number and then sort it into groups, so near misses count less. Make the neighbour step stop at roads and rivers. And test on a third city, ideally in Africa, where building records are rare."

---

## If you don't know an answer
> "That's a good question. I didn't test that directly, so I don't want to guess. My expectation would be X, and I could check it by doing Y."

Judges reward honesty far more than a confident wrong answer.
