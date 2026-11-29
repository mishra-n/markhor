"""House figure style: tick convention, print-size bookkeeping and the summary rcParams.

Nothing here touches matplotlib state at
import: callers opt in with ``apj_style()`` (an ``rc_context``) or ``interior_ticks``.

* ``interior_ticks`` / ``interior_cbar_ticks``: inward ticks, mirrored on the top and
  right spines, applied by every panel so standalone and combined figures agree.
* ``APJ_RC``: rcParams for the combined summary figure, which is authored at SCALE x its
  true printed size (ApJ full width) so usetex sizes are literal points once included.
"""

import os
import re
import shutil

import matplotlib.pyplot as plt

# Final printed size of the combined figure, in inches. ApJ \textwidth is 7.1 in; the
# height keeps the reference mockup's 1.19:1 aspect.
FINAL_W = 7.1
FINAL_H = 6.0

# Author at SCALE x the printed size and include the PDF at \textwidth.
#
# This is not cosmetic. Computer Modern ships separate designs per size, so LaTeX picks
# cmr5/cmr6/cmr7 for text set at 5-7 pt -- wider, heavier letterforms with a larger
# x-height, which read as a different typeface next to the rest of the paper. Authoring
# at 2x puts the sizes in the cmr10/cmr12/cmr17 range; shrinking the whole PDF by half on
# inclusion then lands the same physical text size with the familiar letterforms.
#
# The cost: sizes passed through pt() are in *final printed* points, not canvas points.
SCALE = 2.0

FIG_W = FINAL_W * SCALE
FIG_H = FINAL_H * SCALE


def pt(size):
    """Final printed points (or a point-valued scale) -> canvas points."""
    return size * SCALE


def area(scale):
    """Same, for a marker *area* scale: scatter's `s` is in pt^2, so it needs SCALE^2."""
    return scale * SCALE ** 2


# rcParams for the combined figure only. Standalone panels keep matplotlib's defaults
# (or the caller's), which suit their own canvases.
APJ_RC = {
    "text.usetex": True,
    "font.family": "serif",
    "font.size": pt(6),
    "axes.labelsize": pt(7),
    "axes.titlesize": pt(7.5),
    "xtick.labelsize": pt(5.5),
    "ytick.labelsize": pt(5.5),
    "legend.fontsize": pt(5.5),
    "axes.linewidth": pt(0.6),
    "lines.linewidth": pt(0.8),
    "patch.linewidth": pt(0.6),
    "xtick.major.size": pt(2.4),
    "xtick.minor.size": pt(1.3),
    "xtick.major.width": pt(0.5),
    "xtick.minor.width": pt(0.4),
    "ytick.major.size": pt(2.4),
    "ytick.minor.size": pt(1.3),
    "ytick.major.width": pt(0.5),
    "ytick.minor.width": pt(0.4),
}


def apj_style(usetex=True):
    """``rc_context`` with APJ_RC; ``usetex=False`` for quick renders without LaTeX."""
    rc = dict(APJ_RC)
    rc["text.usetex"] = bool(usetex)
    if not usetex:
        # matplotlib's own layout with its Computer Modern fonts: close to the LaTeX page in look and
        # in text widths, which the layout was budgeted for
        rc.update({"font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                   "axes.formatter.use_mathtext": True, "axes.unicode_minus": False})
    return plt.rc_context(rc)


def interior_ticks(ax, minor=False, labelsize=None):
    """Point every tick inward and mirror it onto the top and right spines.

    ``minor`` defaults to False so this never *adds* minor ticks to a panel that did not
    have them -- the panels that want minors (the SED and the SFMS) turn them on
    themselves, and ``which="both"`` still styles those.
    """
    if minor:
        ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True)
    if labelsize is not None:
        ax.tick_params(which="major", labelsize=labelsize)


def interior_cbar_ticks(cbar, labelsize=None, color="0.25"):
    """Same convention for a colorbar.

    A colorbar has only the one meaningful axis, so there is nothing to mirror --
    ``direction='in'`` puts the ticks inside the coloured bar, where pure black
    disappears against the dark end of a diverging map. Hence the grey default.
    """
    cbar.ax.tick_params(which="both", direction="in", color=color)
    if labelsize is not None:
        cbar.ax.tick_params(which="major", labelsize=labelsize)


# Whether tex_escape escapes for LaTeX. The figure stage turns it off when it draws without LaTeX.
_TEX = True


def tex_available():
    """Whether figures can be drawn with LaTeX: $MARKHOR_USETEX (0 or 1) when set, else whether
    ``latex`` is on PATH."""
    flag = (os.environ.get("MARKHOR_USETEX") or "").strip().lower()
    if flag:
        return flag not in ("0", "false", "no", "off")
    return shutil.which("latex") is not None


def set_tex(on):
    """Escape for LaTeX (the default) or, with ``on`` false, for matplotlib's own text layout, where
    only ``$`` is special."""
    global _TEX
    _TEX = bool(on)


def tex_escape(text):
    """Escape LaTeX specials in plain text (band keys, line names) for usetex."""
    if not _TEX:
        return str(text).replace("$", r"\$")
    out = []
    for ch in str(text):
        if ch in "_#%&$":
            out.append("\\" + ch)
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\~{}")
        else:
            out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# band names (py3.7-safe: sed_fit's diagnostic figure uses them in the bagpipes env)
# ---------------------------------------------------------------------------

HST_FILTER = re.compile(r"^[fF]\d{3,4}[wWmMnNlLxX]$")     # F814W, f160w, ...
# instrument tags, where a label's first word is long or ambiguous ('HSC wide' -> HSC by the first word)
INSTRUMENT_TAG = {"MegaPipe": "MP", "FourStar": "FourStar", "VIKING": "VIK"}


def band_parts(label, key=None):
    """(instrument, filter) of a band label: 'HSC wide $g$' -> ('HSC wide', 'g'),
    'WFC3 $f160w$' -> ('WFC3', 'F160W'); ('', None) without a $...$ group."""
    s = str(label or "")
    groups = re.findall(r"\$([^$]+)\$", s)
    if not groups:
        return "", None
    name = groups[-1].strip()
    if HST_FILTER.match(name):
        name = name.upper()
    return " ".join(re.sub(r"\$[^$]+\$", " ", s).split()), name


def instrument_tag(instrument):
    """The short instrument name of a stamp title or filter subscript ('' for HST)."""
    words = str(instrument or "").split()
    if not words or words[0] in ("HST",):
        return ""
    return INSTRUMENT_TAG.get(words[0], words[0])


def short_title(label, key=None):
    """A stamp title: '$g$ HSC' (filter + instrument), 'F814W' for HST filters; a label
    without $...$ is kept (TeX-escaped)."""
    inst, name = band_parts(label, key)
    if name is None:
        return tex_escape(label or key)
    if HST_FILTER.match(name):
        return name
    tag = instrument_tag(inst)
    return "${}$ {}".format(name, tex_escape(tag)) if tag else "${}$".format(name)


def filter_letter(label, key=None, tagged=False, figure_label=None):
    """The filter panel's letter: ``figure_label`` when set, else the label's last $...$ group
    ('$g$', '$F814W$'), with its instrument as a subscript when ``tagged`` ('$g_{\\rm HSC}$')."""
    if figure_label:
        return str(figure_label)
    inst, name = band_parts(label, key)
    if name is None:
        return r"$\mathrm{{{}}}$".format(tex_escape(label or key))
    tag = instrument_tag(inst)
    if tagged and tag:
        return r"${}_{{\rm {}}}$".format(name, tex_escape(tag))
    return "${}$".format(name)
