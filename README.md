# French to English Seq2Seq Translation

Experiment 4 implements a French-to-English translator in PyTorch. A GRU encoder and decoder use Bahdanau attention. The script normalizes and filters short sentences, trains the model on CPU, and opens an interactive translation prompt.

## Run the experiment

1. Download the [PyTorch tutorial data archive](https://download.pytorch.org/tutorial/data.zip). Extract `data/eng-fra.txt` and place it next to the Python script.
2. In the repository folder, install PyTorch and run the experiment.

```bash
python -m pip install torch
python seq2seq_translation.py --data eng-fra.txt --epochs 5 --evaluate
```

Type a French sentence at the prompt and enter `quit` to exit. The examples printed by `--evaluate` are sampled from the filtered training pairs. They illustrate model output.

## Dataset and report

The tutorial archive provides the exact corpus used for this experiment. It contains 135,842 sentence pairs, of which the script retains 10,599. The SHA-256 of `eng-fra.txt` is `6b0f3decdb78600485b58efb541f5a2ab69ba888742ac04180e013084e40de7c`.

The project's reference is Sean Robertson's [PyTorch sequence-to-sequence translation tutorial](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html). The sentence pairs come from [Tatoeba](https://tatoeba.org/en/downloads). The [experiment report](Experiment_4_Report.pdf) documents the model, training settings, and sample translations.
