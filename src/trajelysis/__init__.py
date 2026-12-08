"""Trajelysis: measure when a reasoning model decides.

A run aligns three clocks on every reasoning trace:

* the text clock: when the answer is first written;
* the behaviour clock: when resampled continuations converge on it;
* the latent clock: when hidden states predict that convergence.
"""

__version__ = "0.2.0"
