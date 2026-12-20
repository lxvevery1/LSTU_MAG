TEX = presentation.tex
PDF = $(TEX:.tex=.pdf)
AUX = $(TEX:.tex=.aux) $(TEX:.tex=.log) $(TEX:.tex=.nav) \
      $(TEX:.tex=.out) $(TEX:.tex=.snm) $(TEX:.tex=.toc)

all: $(PDF)

$(PDF): $(TEX) ../results/figs/*.png ../report/LSTU.jpg
	xelatex -interaction=nonstopmode -halt-on-error $(TEX)
	xelatex -interaction=nonstopmode -halt-on-error $(TEX)

clean:
	rm -f $(AUX)

.PHONY: all clean
