"""Render SHAP's native Matplotlib plots within Streamlit."""

from threading import RLock

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

PLOT_LOCK = RLock()


def render_native(plot, explanation, *, canvas=None, **kwargs):
    with PLOT_LOCK, plt.rc_context({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                                    "axes.unicode_minus": False, "figure.facecolor": "white"}):
        figure = plt.figure()
        try:
            plot(explanation, show=False, **kwargs)
            figure = plt.gcf()
            if plot.__name__ == "waterfall":
                for axis in figure.axes:
                    if axis is figure.axes[0]:
                        axis.xaxis.set_major_locator(MaxNLocator(5))
                        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
            if canvas:
                figure.set_size_inches(*canvas)
                figure.tight_layout(pad=1.0)
            st.pyplot(figure, width="stretch", bbox_inches=None if canvas else "tight")
        finally:
            plt.close(figure)
