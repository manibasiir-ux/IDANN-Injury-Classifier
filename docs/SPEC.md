# IDANN technical notes

[Project overview](../README.md) · [Notebook](../notebooks/injury_coder.ipynb) · [Live app](https://maniiib-idann.hf.space/)

## Data provenance

The [OSHA Severe Injury Reports](https://www.osha.gov/severe-injury-reports) snapshot covers January 2015 through December 2025. The extracted file `January2015toDecember2025.csv` has SHA-256

```text
873496eafbc48f0beb9c785da162603d0846c3a6b747b5ac1f2717af437d341c
```

[Data preparation](../src/injury_coder/prepare_data.py) uses the first digit of the Event code as the target and Final Narrative as the only model input. Dates determine the split. IDs support traceability.

Of 106,827 records, 832 were nonclassifiable and 51 were duplicate copies. The duplicate key ignores case and collapses whitespace. The earliest record is retained when labels agree. No conflicting duplicate groups remained after excluding division 9. This check does not catch paraphrases.

| Split | Years | Rows | Role |
| --- | --- | ---: | --- |
| Train | 2015 to 2022 | 78,525 | Vocabulary, class counts and model fitting |
| Validation | 2023 | 8,887 | Development and comparison |
| Historical test | 2024 to 2025 | 18,532 | Previously used for tuning, unsuitable for an independent estimate |

The [integrity test](../tests/test_data.py) checks date ranges, row counts, nonempty narratives, duplicate keys and label consistency. It expects this exact snapshot.

## Models

**Baseline.** [The baseline script](../src/injury_coder/baseline.py) fits word unigrams and bigrams on the training reports with a 50,000-feature limit, sublinear term frequency and a minimum document frequency of two. Logistic regression uses balanced class weights.

**CNN.** The exported model accepts a batch of strings. It lowercases the text, replaces HTML line breaks, removes punctuation and uses a training-only vocabulary capped at 20,000 tokens. Each input becomes 100 token IDs and then 100 vectors of dimension 20.

Three width-five convolutions use 256, 128 and 128 filters. The first two blocks use max pooling. Global average pooling feeds a 64-unit dense layer and seven softmax scores. Training uses dropout of 0.5, Adam with a learning rate of 0.00015, sparse categorical cross-entropy, batch size 120 and 45 epochs. Each class receives the total training count divided by its own count. The seed is 42.

## Validation by division

Each row gives the OIICS division and the corresponding class index in [the label map](../app/label_map.json). Scores use the highest-scoring class for every validation report, including predictions below the review threshold.

| Division | Index | Reports | CNN precision | CNN recall | CNN F1 | Baseline F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Violence and other injuries by persons or animals | 0 | 223 | .846 | .910 | .877 | .906 |
| 2. Transportation incidents | 1 | 824 | .746 | .843 | .792 | .836 |
| 3. Fires and explosions | 2 | 162 | .774 | .932 | .846 | .885 |
| 4. Falls, slips, trips | 3 | 2,754 | .937 | .927 | .932 | .952 |
| 5. Exposure to harmful substances or environments | 4 | 757 | .925 | .915 | .920 | .948 |
| 6. Contact with objects and equipment | 5 | 4,049 | .952 | .919 | .936 | .949 |
| 7. Overexertion and bodily reaction | 6 | 118 | .652 | .763 | .703 | .832 |

The [CNN report](../results/cnn_validation.json) and [baseline report](../results/baseline_validation.json) include full-precision metrics and confusion matrices. Rows are recorded labels and columns are predicted labels.

## Where the CNN struggled

The CNN misclassified 780 reports. In 164 cases it predicted transportation for an equipment-contact report. In the reverse direction it made 88 errors. These two directions account for 252 of the 780 errors. Overexertion had the lowest F1, with 90 of 118 recorded cases identified.

The following examples paraphrase real 2023 validation records. The explanations are hypotheses about ambiguous wording. They do not establish which features drove the network.

| OSHA ID | Narrative summary | Recorded -> predicted | What a reviewer should check |
| --- | --- | --- | --- |
| 2023010012 | A worker tripped over a lamp cord, fell and was cut by broken glass. | Falls -> contact | The glass explains the wound. The preceding trip explains the fall. |
| 2023010305 | Roof trusses collapsed onto people inspecting them from the ground. | Contact -> falls | The trusses fell. The worker was standing on the ground. |
| 2023010462 | A worker moving a cow trapped a finger between the cow and a gate. | Persons or animals -> contact | Both the animal and the gate contributed to the injury. |
| 2023010639 | A breaker exploded during installation and burned a worker. | Exposure -> fires and explosions | The brief report mentions an explosion but gives little detail about the electrical event. A reviewer would need more context. |

## Rechecking the export

The [saved CNN results](../results/cnn_validation.json) came from the model with SHA-256

```text
7b8dfd1410057a5f8ee0174f69ae851b33292fc380688d5a5874a9cfd0fbe070
```

Use the local dependencies in [requirements.txt](../requirements.txt). With the processed data and downloaded model in place, start a fresh notebook kernel.

1. Run the notebook from the imports through the cell that defines `val_ds`. This also registers the custom text standardization function.
2. Skip model construction, fitting, historical test evaluation and saving. Resume at `keras.models.load_model`.
3. Run the two following cells. The evaluation function collects labels and predictions in the same pass. Both arrays should have shape `(8887,)`. Compare the printed metrics with the saved report.

The exported vectorizer carries its own vocabulary. The local verification used Python 3.13 and Keras 3.15.0. The Hugging Face deployment used Python 3.12.12 and Keras 3.15.1. Both used TensorFlow 2.21.0. Retraining can produce different weights across environments.
