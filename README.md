# Name replacement CLI

The CLI uses the existing [Hugging Face NER model](https://huggingface.co/nikhilgawai007/token_classification_NER) to identify person names and replace each detected name with `XXXXX`.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

```sh
python name_replacement.py input.txt
python name_replacement.py input.txt > processed.txt
```

The CLI reads a UTF-8 file and writes processed text to standard output. Use a different file when redirecting the output. The first run on nonblank text downloads the model into the Hugging Face cache. Later runs can use the cached files.

If this workspace already contains the `.model-cache` directory from verification, use it to run offline.

```sh
HF_HOME="$PWD/.model-cache" HF_HUB_OFFLINE=1 python name_replacement.py input.txt
```

For example, if the model detects `Priya Shah` in `Priya Shah sent the report.`, the CLI prints `XXXXX sent the report.` The model can miss names or mark other text as a name. Review the result before sharing sensitive text.

To call the application from Python, use `load_detector()` once and pass the returned detector to `process_text(text, detector)` for each input. `replace_names(text, detections)` can also be called with existing detections.

The model runs on CPU and uses overlapping token windows for longer text. The CLI loads one detector per invocation and lets Python release ordinary objects when they go out of scope. Exiting the process releases the model's remaining memory.
