import matplotlib.pyplot as plt

INK = "#172D3D"
MUTED = "#4E6473"
GRID = "#DCE6EA"
BG = "#FAFCFC"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": GRID,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "figure.dpi": 150,
            "savefig.dpi": 210,
        }
    )
