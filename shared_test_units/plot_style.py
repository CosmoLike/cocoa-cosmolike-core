"""Matplotlib defaults for test figures.

How to read this module
-----------------------
Call configure_plotting for a standalone renderer, or set_figure_style
inside an existing matplotlib context. close_created_figures contains figure
lifetime to one drawing call.


Importing this module leaves notebooks and non-plotting test workers alone.
A standalone plotting command calls configure_plotting before importing
pyplot. A test drawing inside an existing rc_context calls set_figure_style
so matplotlib restores the caller's settings when it finishes.
"""

from functools import wraps


def close_created_figures(function):
    """Close only figures opened by one plot call, even when drawing fails.

    Matplotlib assigns each open figure a number. The wrapper remembers the
    numbers already owned by the caller and closes only newly opened ones
    after the plot returns or raises. ``wraps`` preserves the public name,
    signature and docstring of the plotting function.
    """
    @wraps(function)
    def wrapped(*args, **kwargs):
        """Call the plot and release the figures it opened."""
        from matplotlib import pyplot as plt

        already_open = set(plt.get_fignums())
        try:
            return function(*args, **kwargs)
        finally:
            for number in plt.get_fignums():
                if number not in already_open:
                    plt.close(number)
    return wrapped


def set_figure_style():
    """Set the common typeface, axes, ticks, legend and output defaults."""
    # Set the shared figure conventions at draw time so imports do not alter notebooks.
    import matplotlib

    matplotlib.rcParams['mathtext.fontset'] = 'stix'
    matplotlib.rcParams['font.family'] = 'STIXGeneral'
    matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
    matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
    matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
    matplotlib.rcParams['xtick.bottom'] = True
    matplotlib.rcParams['xtick.top'] = False
    matplotlib.rcParams['ytick.right'] = False
    matplotlib.rcParams['axes.edgecolor'] = 'black'
    matplotlib.rcParams['axes.linewidth'] = '1.0'
    matplotlib.rcParams['axes.labelsize'] = 'medium'
    matplotlib.rcParams['axes.grid'] = True
    matplotlib.rcParams['grid.linewidth'] = '0.0'
    matplotlib.rcParams['grid.alpha'] = '0.18'
    matplotlib.rcParams['grid.color'] = 'lightgray'
    matplotlib.rcParams['legend.labelspacing'] = 0.77
    matplotlib.rcParams['savefig.bbox'] = 'tight'
    matplotlib.rcParams['savefig.format'] = 'pdf'


def use_agg():
    """Select a file-only backend before pyplot loads, leaving style alone."""
    import matplotlib

    matplotlib.use("Agg")


def configure_plotting():
    """Use the file-only backend and the common style for a plotting command."""
    use_agg()
    set_figure_style()


def set_emulator_figure_style():
    """Use the larger labels of the emulator and CAMB comparison panels."""
    import matplotlib

    set_figure_style()
    matplotlib.rcParams['axes.labelsize'] = 24
    matplotlib.rcParams['xtick.labelsize'] = 22
    matplotlib.rcParams['ytick.labelsize'] = 19
    matplotlib.rcParams['legend.fontsize'] = 22
    matplotlib.rcParams['figure.titlesize'] = 26
