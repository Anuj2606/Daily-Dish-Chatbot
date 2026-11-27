# Intent classifier report

Train: 457 messages. Test: 150 messages (separate file, used once, not for tuning).

## Model comparison (test set)

| model | accuracy | macro-F1 |
|---|---|---|
| majority class | 0.167 | 0.048 |
| old regex router | 0.413 | 0.330 |
| TF-IDF + logistic regression | 0.873 | 0.873 |

Chosen: TF-IDF + logistic regression, C=10 (5-fold CV macro-F1 on train = 0.807).

## Per-intent results (chosen model, test set)

| intent | precision | recall | f1 | n |
|---|---|---|---|---|
| faq | 0.77 | 0.92 | 0.84 | 25 |
| menu | 0.88 | 0.88 | 0.88 | 25 |
| booking | 0.88 | 0.92 | 0.90 | 25 |
| complaint | 0.96 | 0.96 | 0.96 | 25 |
| smalltalk | 0.87 | 0.80 | 0.83 | 25 |
| out_of_scope | 0.90 | 0.76 | 0.83 | 25 |

## Confusion matrix (rows = true intent, columns = predicted)

```
                     faq      menu   booking complaint smalltalk out_of_sc
faq                   23         0         1         0         1         0
menu                   1        22         0         1         0         1
booking                2         0        23         0         0         0
complaint              0         0         1        24         0         0
smalltalk              3         1         0         0        20         1
out_of_scope           1         2         1         0         2        19
```

## Confidence threshold

threshold = 0.32, chosen on cross-validated predictions with a cost model (wrong action = -1, clarifying question = -0.3, correct = +1). The model acts on 97% of messages at 83% accuracy; below the threshold the bot asks the user to clarify (there the model is right only 20% of the time, so guessing would be worse).

## Test-set mistakes (19)

| message | true | predicted | confidence |
|---|---|---|---|
| what is the maximum party size for a table | faq | booking | 0.49 |
| what days are you closed | faq | smalltalk | 0.62 |
| what would you recommend for a group of four | menu | out_of_scope | 0.40 |
| sabse sasta kya hai | menu | faq | 0.83 |
| i want a light meal | menu | complaint | 0.34 |
| we want to have dinner at your place on saturday can you reserve | booking | faq | 0.52 |
| i need seating for a group of 8 this saturday | booking | faq | 0.38 |
| waited more than an hour for a table i had reserved | complaint | booking | 0.60 |
| pleasure talking to you | smalltalk | faq | 0.71 |
| cheers | smalltalk | faq | 0.32 |
| what should i call you | smalltalk | menu | 0.52 |
| howdy | smalltalk | out_of_scope | 0.40 |
| sup | smalltalk | faq | 0.28 |
| write me a poem about love | out_of_scope | smalltalk | 0.47 |
| reserve a cab for tomorrow morning | out_of_scope | booking | 0.75 |
| order groceries from bigbasket | out_of_scope | faq | 0.32 |
| which team won yesterday | out_of_scope | menu | 0.36 |
| translate thank you into hindi | out_of_scope | smalltalk | 0.65 |
| what is bitcoin | out_of_scope | menu | 0.51 |
