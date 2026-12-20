# Does a fixed preference for first place explain the change?

In the ordinary user question Glimmer selected the first sound 305 times and the second 31 times when the vectors were randomly oriented. With the word orientation these counts were 163 and 125. The frequent first option creates an alternative explanation for the 34.5 point gain. Better calibration alone can improve accuracy. Here we ask whether the evidence itself became more discriminative in the recorded logits. This is a post hoc diagnostic motivated by the observed answers.

Take every pair of different trials that share the same animal task, exact text prompt and temporary letter assignment. Exclude pairs that use any identical recording in any role, and trials with an internal duplicate. Choose two targets for separate analyses. The primary target is the reference with highest cosine and the secondary one is the released correct answer. Retain pairs with different targets. If the first trial calls for letter A and the second for B, compare the two possible assignments by their summed log probabilities. Ask which is larger.

~~~
intended pairing     first(A) + second(B)
exchanged pairing    first(B) + second(A)
~~~

Each trial contributes once under either arrangement and so does each letter. The normalizer cancels and one can use the logged logits. Any fixed offset for A or B conditional on the domain, position and text template cancels exactly. So do changes in the score common to all alternatives of a trial. The result can still depend on interaction effects or sample-specific scaling. It is an evidence diagnostic, with both target labels supplied to the scorer. It does not provide an answer to the original task.

Compare random versus word orientation in both the pooled and texture arms. Include broken-query and translated-word controls from the same ordinary prompt. Check ordinary margins for each unordered pair, a 50% tie contribution, the mean over all eligible pairs and the equal-weight mean across nonempty domain, template and letter-pair cells. Verify exact invariance to test offsets. Add the direct cosine scores in the pooled arm. The choice based on those numbers is perfectly discriminative by construction when the target itself is cosine. Repeat by task. Use the 1,000 disjoint file selections as a descriptive sensitivity. Give paired percentile intervals based on 9,999 query-identity resamples. Each pair has weight equal to the product of its two query multiplicities. Pairs are highly dependent. Neither this analysis nor these intervals eliminate dependencies among shared supports, systematic confounds, or repeated testing.
