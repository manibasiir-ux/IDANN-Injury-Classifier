# IDANN | Injury Description Analysis Neural Network

[**Try IDANN live**](https://maniiib-idann.hf.space/) · [Hugging Face Space](https://huggingface.co/spaces/Maniiib/IDANN) · [Training notebook](notebooks/injury_coder.ipynb) · [Results and error analysis](docs/SPEC.md)

## What does IDANN classify?

A machine operator clears a jam and catches a hand between two rollers. How should a safety analyst code the event? IDANN reads an English incident report and suggests one of seven **Occupational Injury and Illness Classification System (OIICS) event divisions** for a human reviewer.

Try **Machine rollers** to see a suggested division. Expand **Other category scores** to compare the alternatives. Then select **Vague report** to see how the app flags a prediction for review.

![IDANN classifies a machine incident, expands six alternatives and flags a vague report for human review](docs/demo.gif)

## Dataset and labels

The [OSHA Severe Injury Reports](https://www.osha.gov/severe-injury-reports) snapshot covers January 2015 through December 2025. Each example pairs a written incident description (`Final Narrative`) with the first digit of its `Event` code. That digit identifies **how the injury happened**. For example, a broken wrist could result from a fall or from contact with machinery. The narrative helps distinguish the two.

Of 106,827 reports, [data preparation](src/injury_coder/prepare_data.py) excluded 832 nonclassifiable reports and 51 duplicate copies, leaving **105,944 reports**. The split follows the incident date.

| Split | Years | Reports |
| --- | --- | ---: |
| Training | 2015 to 2022 | 78,525 |
| Validation | 2023 | 8,887 |
| Historical test, used during development | 2024 to 2025 | 18,532 |

The model uses labels 0 through 6 for OIICS divisions 1 through 7. The examples below are illustrative.

| Label | Event division | Training reports | Example |
| ---: | --- | ---: | --- |
| 0 | Violence and other injuries by persons or animals | 1,896 | A dog bites a delivery driver. |
| 1 | Transportation incidents | 6,927 | A delivery truck collides with another vehicle. |
| 2 | Fires and explosions | 1,379 | A gas tank explodes. |
| 3 | Falls, slips, trips | 24,126 | A worker falls from a ladder. |
| 4 | Exposure to harmful substances or environments | 6,467 | A cleaner inhales ammonia fumes. |
| 5 | Contact with objects and equipment | 36,394 | A roller traps an operator's hand. |
| 6 | Overexertion and bodily reaction | 1,336 | A mechanic strains a shoulder lifting a motor. |

### Class imbalance

Equipment contact appears over 27 times as often as overexertion in training. I gave rarer classes more weight during training and reported **macro-F1** alongside accuracy. Macro-F1 averages the seven class F1 scores equally, so a poor result on a rare class is easier to spot.

## Model architecture

The exported TensorFlow/Keras model accepts raw English text. It contains the same standardization and vectorization steps used during training. The CNN learns patterns in nearby words and combines them into a single prediction for the report.

<details>
<summary>View the CNN layers in order</summary>

| Stage | Configuration |
| --- | --- |
| TextVectorization | Up to 20,000 vocabulary entries, 100 tokens per report |
| Embedding | 20 values per token |
| Conv1D block 1 | 256 filters, width 5, ReLU, dropout 0.5, max pooling of size 2 |
| Conv1D block 2 | 128 filters, width 5, ReLU, dropout 0.5, max pooling of size 2 |
| Conv1D block 3 | 128 filters, width 5, ReLU, dropout 0.5 |
| GlobalAveragePooling1D | Average each channel across the sequence |
| Dense | 64 units, ReLU, dropout 0.5 |
| Output | 7 units, softmax |

</details>

## Why use a baseline?

I wanted to know whether the CNN could beat a simpler classifier that uses individual words and two-word phrases. That comparison model is the **baseline**.

For example, *fell from* and *caught between* can help distinguish a fall from equipment contact. **TF-IDF** gives words and phrases numerical weights based on how often they occur in a report and how common they are across training reports. **Logistic regression** learns how strongly each feature supports each category.

| | Baseline | IDANN |
| --- | --- | --- |
| Text representation | Up to 50,000 word and word-pair features | Learned embeddings for a vocabulary of up to 20,000 entries |
| Classifier | Logistic regression | 1D convolutional neural network |
| Class weights | Balanced by class frequency | Training count divided by class count |

## How well did it work?

Both models trained on the same reports. Each validation score includes all 8,887 reports from 2023, even when the app would flag a prediction for review.

| Model | Validation accuracy | Macro-F1 |
| --- | ---: | ---: |
| [TF-IDF + balanced logistic regression](results/baseline_validation.json) | **93.46%** | **0.9012** |
| [Exported TensorFlow CNN](results/cnn_validation.json) | 91.22% | 0.8579 |

The baseline performed better overall and on every division by F1. Recurring phrases may explain some of the baseline's advantage, though this comparison alone cannot establish why it won. The demo runs the CNN to show how one saved Keras model handles raw text, vectorization and classification. For an accuracy-first pilot, I would start with the baseline and evaluate both models on new reports.

**Evaluation limit.** The 18,532 reports from 2024 and 2025 influenced architecture and hyperparameter choices. They are part of development history. An independent final score requires fresh, untouched data.

## Repository structure

<details>
<summary>Explore all 19 files and what they do</summary>

### Training and data preparation

| File | Purpose |
| --- | --- |
| [notebooks/injury_coder.ipynb](notebooks/injury_coder.ipynb) | Builds the text pipeline, trains and evaluates the CNN, and exports the model. |
| [src/injury_coder/prepare_data.py](src/injury_coder/prepare_data.py) | Cleans reports, removes duplicates, maps labels and splits the data by year. |
| [src/injury_coder/baseline.py](src/injury_coder/baseline.py) | Fits TF-IDF and logistic regression and saves validation results. |
| [src/injury_coder/__init__.py](src/injury_coder/__init__.py) | Marks the directory as a Python package. |

### Demo

| File | Purpose |
| --- | --- |
| [app/app.py](app/app.py) | Loads the model, checks inputs and displays predictions in Gradio. |
| [app/style.css](app/style.css) | Styles the desktop and mobile layouts. |
| [app/idann.svg](app/idann.svg) | Provides the application banner. |
| [app/label_map.json](app/label_map.json) | Maps model indices to OIICS divisions and names. |
| [app/requirements.txt](app/requirements.txt) | Lists dependencies for the local demo. |
| [Open IDANN.cmd](Open%20IDANN.cmd) | Starts or reopens the demo on Windows. |

### Results and tests

| File | Purpose |
| --- | --- |
| [results/cnn_validation.json](results/cnn_validation.json) | Records the exported model's hash, per-class scores and confusion matrix. |
| [results/baseline_validation.json](results/baseline_validation.json) | Records baseline metrics, the confusion matrix and influential terms by class. |
| [tests/test_data.py](tests/test_data.py) | Checks split sizes, years, duplicate or empty reports and label mappings. |

### Documentation and setup

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Introduces the project and explains how to run it. |
| [docs/SPEC.md](docs/SPEC.md) | Documents the data snapshot, model settings and errors on real validation reports. |
| [docs/demo.gif](docs/demo.gif) | Shows a prediction, the alternative scores and the review warning. |
| [requirements.txt](requirements.txt) | Includes demo dependencies and adds training, evaluation and notebook tools. |
| [.gitignore](.gitignore) | Excludes datasets, model binaries, local environments and logs from Git. |
| [LICENSE](LICENSE) | Contains the MIT license for the code. |

</details>

## Run the demo locally

Use Python 3.13. The commands below assume the repository root and an activated virtual environment. For example, on Windows PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r app/requirements.txt
```

Create a `models` directory and save the [exported model](https://huggingface.co/spaces/Maniiib/IDANN/resolve/main/idann.keras) as `models/idann.keras`. The app includes the label map. You can run it without downloading the OSHA data.

```bash
python app/app.py
```

Open [localhost on port 7860](http://127.0.0.1:7860). On Windows, `Open IDANN.cmd` starts or reopens the demo using the project’s `.venv`. If another service occupies port 7860, set `GRADIO_SERVER_PORT` to an available port and run the Python command directly.

## Reproduce the experiments

1. Install the full environment with `python -m pip install -r requirements.txt`.
2. Download the January 2015 through December 2025 snapshot of [OSHA Severe Injury Reports](https://www.osha.gov/severe-injury-reports). Extract the CSV to `data/raw/January2015toDecember2025.csv`. Check the [snapshot hash](docs/SPEC.md#data-provenance) if the download has changed.
3. Run the following commands from the repository root.

```bash
python src/injury_coder/prepare_data.py
python -m unittest discover -s tests -v
python src/injury_coder/baseline.py
python -m jupyterlab
```

Open [the notebook](notebooks/injury_coder.ipynb) and select the project environment. Running all cells trains the CNN for 45 epochs and writes `models/idann.keras`. **Back up the downloaded model before training** if you want to keep both. The baseline script regenerates its JSON report. The notebook prints CNN metrics. The committed CNN report records a separate validation run using the downloaded model. See [evaluation instructions](docs/SPEC.md#rechecking-the-export) to check it without retraining.

## Intended use and limits

- Use fictional or de-identified reports. A reviewer should check the original narrative before recording a code.
- The model sees only the first 100 tokens. It suggests how the event happened. It cannot determine injury severity, fault or root cause.
- The app rejects blank input and reports with fewer than three recognized tokens. Other unrelated text can still receive a label.
- Scores are uncalibrated. A score below 70% triggers a review message. The threshold is provisional. Even a high score can be wrong.
- Training data covers severe injuries under federal OSHA jurisdiction. Performance on near misses, minor incidents or internal company notes is unknown.

## Authorship and license

I wrote the TensorFlow/Keras pipeline, CNN, training, evaluation, export and prediction logic. AI assistance covered data preparation, the classical baseline, data checks, Gradio integration, packaging and documentation.

Project code is available under the [MIT License](LICENSE). OSHA is the source of the incident reports. The raw and processed datasets and model weights are distributed separately from this repository.
