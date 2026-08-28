"""Convert paper/manuscript.md to a Word .docx (tables + embedded figures)."""
import os
import pypandoc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PAPER = os.path.join(ROOT, "paper")
FIG = os.path.join(ROOT, "figures")
src = os.path.join(PAPER, "manuscript.md")
out = os.path.join(PAPER, "manuscript.docx")

pypandoc.convert_file(
    src, "docx", outputfile=out,
    extra_args=[f"--resource-path={FIG}", "--toc", "--toc-depth=2"],
)
print("wrote", out, os.path.getsize(out), "bytes")
