# IDANN | Injury Description Analysis Neural Network

[Try the live demo](https://maniiib-idann.hf.space/) · [Hugging Face Space](https://huggingface.co/spaces/Maniiib/IDANN) · [Training notebook](notebooks/injury_coder.ipynb) · [Results and error analysis](docs/SPEC.md)

A machine operator clears a jam and catches a hand between two rollers. How should a safety analyst code the event? IDANN reads an English incident report and suggests one of seven **Occupational Injury and Illness Classification System (OIICS) event divisions** for a human reviewer.

Try **Machine rollers** to see a suggested division. Expand **Other category scores** to compare the alternatives. Then select **Vague report** to see how the app flags a prediction for review.

![IDANN classifies a machine incident, expands six alternatives and flags a vague report for human review](docs/demo.gif)

## How well did it work?

Both models used the same 78,525 training reports from 2015 to 2022 and the same 8,887 validation reports from 2023. Macro-F1 gives each division equal weight. It matters here because contact with objects and equipment accounts for 4,049 validation reports, while overexertion accounts for 118.

| Model | Validation accuracy | Macro-F1 |
| --- | ---: | ---: |
| [TF-IDF + balanced logistic regression](results/baseline_validation.json) | **93.46%** | **0.9012** |
| [Exported TensorFlow CNN](results/cnn_validation.json) | 91.22% | 0.8579 |

The baseline performed better overall and on every division by F1. The demo runs the CNN to show how one saved Keras model handles raw text, vectorization and classification. For an accuracy-first pilot, I would start with the baseline and evaluate both models on new reports.

**Evaluation limit.** The 18,532 reports from 2024 and 2025 influenced architecture and hyperparameter choices. They are part of development history. An independent final score requires fresh, untouched data.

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

Mani Basir wrote the TensorFlow/Keras pipeline, CNN, training, evaluation, export and prediction logic with AI-assisted review and debugging. AI assistance also covered data preparation, the classical baseline, data checks, Gradio integration, packaging and documentation.

Project code is available under the [MIT License](LICENSE). OSHA is the source of the incident reports. The raw and processed datasets and model weights are distributed separately from this repository.
