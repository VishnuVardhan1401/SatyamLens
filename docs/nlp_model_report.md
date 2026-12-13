clean_claim,label_id,predicted_label_id
We have less Americans working now than in the 70s.,2,4
Says Having organizations parading as being social welfare organizations and then being involved in the political combat harkens back to why the statute a hundred years ago said that they were prohibited.,1,2
Says nearly half of Oregons children are poor.,3,5
"Says when armed civilians stop mass shootings with guns, an average of 2.5 people die; otherwise, an average of 18 people die.",1,3
Says Tennessee is providing millions of dollars to virtual school company for results at the bottom of the bottom.,5,3

## Custom Claim Inference Verification

The fine-tuned RoBERTa model was evaluated using four manually selected claims outside the LIAR benchmark and one invalid input.

| Claim | Expected Label | Predicted Label | Model Score |
|---|---|---|---|
| The Earth revolves around the Sun. | true | false | 0.361771 |
| The Earth is completely flat. | false | false | 0.386313 |
| Drinking hot water can cure every viral infection. | false | false | 0.334478 |
| India's Chandrayaan-3 successfully landed on the Moon in August 2023. | true | false | 0.323868 |
| Empty input | Rejected | ValueError | N/A |

### Observations

- All four valid claims were successfully processed by the inference pipeline.
- Two of the four claims received correct labels.
- All four predictions were assigned the false class.
- Empty input was correctly rejected.
- Every prediction was marked as unverified and requiring external evidence.

### Limitations

The model demonstrates limited generalization to claims outside the LIAR dataset's primary political domain. The observed predictions suggest possible class bias and domain mismatch, although the small sample size prevents definitive conclusions.

The classifier's probabilities are uncalibrated and must not be interpreted as factual confidence scores.

Phase 4 will introduce evidence retrieval and natural language inference to support evidence-based claim verification.