.PHONY: setup test demo eval demo-text-video eval-text-video all

PYTHON := .venv/bin/python

setup:
	bash setup.sh

test:
	bash -o pipefail -c '$(PYTHON) -m pytest -v -s tests/ 2>&1 | tee docs/test_log.txt'

demo:
	$(PYTHON) -m src.app

eval:
	$(PYTHON) -m src.evaluate --eval-dir data/eval --out-dir outputs

demo-text-video:
	$(PYTHON) -m src.cli video-text --input data/samples/video/sample_clip.mp4 --prompt "boy and bicycle" --output outputs/text_video/demo_run

eval-text-video:
	$(PYTHON) -m src.evaluate_video --out-dir outputs/text_video_eval

all: setup test eval
