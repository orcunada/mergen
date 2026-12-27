# Build the paper from the measurements, with the audit as a gate.
#
# `make paper` will not produce a PDF if a number in the prose cannot be
# traced to results/numbers.json. That is deliberate: a number transcribed by
# hand is the one step at which a reported value can drift from the
# measurement behind it, and the gate removes the step.

PYTHON ?= python3
# make predefines TEX as "tex", so ?= would not take; use our own name.
LATEX  := pdflatex
TEXDIR  = tex

.PHONY: all index features experiments anfis cnn aasist crossdata waveforms tables figures audit paper determinism clean help

help:
	@echo "make index        resolve the remote archives once (~30 s, no audio)"
	@echo "make features     stream every corpus, write data/features_v3/ (~1 h)"
	@echo "make experiments  write results/numbers.json"
	@echo "make anfis        write results/anfis.json"
	@echo "make cnn          train the learned baseline, write results/cnn.json"
	@echo "make tables       regenerate tex/tables/ from the JSON"
	@echo "make figures      regenerate tex/figures/ from the JSON"
	@echo "make audit        fail if a number in the prose is untraceable"
	@echo "make paper        audit, then compile tex/mergen.pdf"
	@echo "make all          everything, in order"
	@echo "make determinism  rebuild the features and diff them (~1 h, network)"
	@echo "make waveforms    cache the 16 kHz windows the detectors read (~2.5 h, 3 GB)"
	@echo "make aasist       the released AASIST under the same controls"
	@echo "make crossdata    FakeMusicCaps: the codec moved, the generator fixed"

all: features experiments anfis cnn paper

index:
	$(PYTHON) -c "from mergen import corpora; print(corpora.build_sonics_part_index(), 'members')"
	$(PYTHON) -c "from mergen import corpora; print(corpora.build_78rpm_index(700), 'items')"

features:
	$(PYTHON) scripts/01_build_features.py --workers 6

experiments:
	$(PYTHON) scripts/02_experiments.py

anfis:
	$(PYTHON) scripts/03_anfis.py

# Needs torch. If it is not installed the rest of the paper still builds; the
# representation table and figure simply lose their third row.
cnn:
	$(PYTHON) scripts/07_cnn_baseline.py

# The published-detector comparison. Needs the waveform cache and a checkout
# of the official implementation, which mergen/aasist.py will tell you how to
# fetch. Kept out of `all` because the fine-tuning runs are measured in hours,
# while `embed,zero_shot,probe` only needs one forward pass over the cache.
waveforms:
	$(PYTHON) scripts/09_build_waveforms.py --workers 6

aasist:
	$(PYTHON) scripts/10_aasist.py --only embed,zero_shot,probe

# Needs the FakeMusicCaps clips in the cache, which `make waveforms` builds
# along with the rest; --only fakemusiccaps adds them to an existing cache.
crossdata:
	$(PYTHON) scripts/09_build_waveforms.py --only fakemusiccaps --workers 4
	$(PYTHON) scripts/10_aasist.py --only crossdata

tables:
	$(PYTHON) scripts/04_tables.py

figures:
	$(PYTHON) scripts/05_figures.py

audit:
	$(PYTHON) scripts/06_audit.py

paper: tables figures audit
	cd $(TEXDIR) && $(LATEX) -interaction=nonstopmode mergen.tex >/dev/null
	cd $(TEXDIR) && bibtex mergen >/dev/null
	cd $(TEXDIR) && $(LATEX) -interaction=nonstopmode mergen.tex >/dev/null
	cd $(TEXDIR) && $(LATEX) -interaction=nonstopmode mergen.tex >/dev/null
	@echo "wrote $(TEXDIR)/mergen.pdf"

# Rebuilds every corpus from the archives and diffs the result against the
# build already on disk. Slow and network-bound, so it is not part of `all`,
# but it is what the reproducibility claim in the paper actually rests on.
REBUILD ?= build/rebuild
determinism:
	$(PYTHON) scripts/01_build_features.py --workers 6 --out $(REBUILD)
	$(PYTHON) scripts/08_check_determinism.py data/features_v3 $(REBUILD) --quiet

clean:
	rm -f $(TEXDIR)/*.aux $(TEXDIR)/*.log $(TEXDIR)/*.bbl $(TEXDIR)/*.blg \
	      $(TEXDIR)/*.out $(TEXDIR)/*.toc $(TEXDIR)/*.dvi
