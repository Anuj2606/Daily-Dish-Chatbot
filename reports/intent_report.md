# Intent classifier report

Train: 355 messages. Test: 150 messages (separate file, used once, not for tuning).

## Model comparison (test set)

| model | accuracy | macro-F1 |
|---|---|---|
| majority class | 0.167 | 0.048 |
| old regex router | 0.413 | 0.330 |
| TF-IDF + logistic regression | 0.880 | 0.878 |

Chosen: TF-IDF + logistic regression, C=100 (5-fold CV macro-F1 on train = 0.806).

## Per-intent results (chosen model, test set)

| intent | precision | recall | f1 | n |
|---|---|---|---|---|
| faq | 0.91 | 0.84 | 0.88 | 25 |
| menu | 0.85 | 0.88 | 0.86 | 25 |
| booking | 0.89 | 1.00 | 0.94 | 25 |
| complaint | 0.86 | 0.96 | 0.91 | 25 |
| smalltalk | 0.91 | 0.84 | 0.88 | 25 |
| out_of_scope | 0.86 | 0.76 | 0.81 | 25 |

## Confusion matrix (rows = true intent, columns = predicted)

```
                     faq      menu   booking complaint smalltalk out_of_sc
faq                   21         1         1         0         1         1
menu                   1        22         0         1         0         1
booking                0         0        25         0         0         0
complaint              0         0         1        24         0         0
smalltalk              1         1         0         1        21         1
out_of_scope           0         2         1         2         1        19
```

## Confidence threshold

threshold = 0.38, chosen on cross-validated predictions with a cost model (wrong action = -1, clarifying question = -0.3, correct = +1). The model acts on 96% of messages at 83% accuracy; below the threshold the bot asks the user to clarify (there the model is right only 15% of the time, so guessing would be worse).

## Test-set mistakes (18)

| message | true | predicted | confidence |
|---|---|---|---|
| what is the maximum party size for a table | faq | booking | 0.75 |
| for how long will my reservation be held | faq | out_of_scope | 0.34 |
| is your menu on the website | faq | menu | 0.53 |
| what days are you closed | faq | smalltalk | 0.75 |
| what would you recommend for a group of four | menu | out_of_scope | 0.46 |
| sabse sasta kya hai | menu | faq | 0.65 |
| i want a light meal | menu | complaint | 0.45 |
| waited more than an hour for a table i had reserved | complaint | booking | 0.76 |
| pleasure talking to you | smalltalk | faq | 0.79 |
| cheers | smalltalk | complaint | 0.28 |
| what should i call you | smalltalk | menu | 0.71 |
| howdy | smalltalk | out_of_scope | 0.48 |
| solve this equation for me | out_of_scope | complaint | 0.47 |
| reserve a cab for tomorrow morning | out_of_scope | booking | 0.86 |
| order groceries from bigbasket | out_of_scope | complaint | 0.46 |
| which team won yesterday | out_of_scope | menu | 0.65 |
| translate thank you into hindi | out_of_scope | smalltalk | 0.73 |
| what is bitcoin | out_of_scope | menu | 0.56 |
