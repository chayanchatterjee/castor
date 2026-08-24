CASTOR documentation
====================

CASTOR is a transformer-based pipeline for gravitational-wave detection,
training, continuous-data inference, and sensitivity evaluation.

.. note::

   CASTOR is under active development. The first public release will document
   the workflow used for the accompanying analysis.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Installation

      Install the current development version from a local clone with
      ``python -m pip install -e .``.

   .. grid-item-card:: Command-line tools

      CASTOR provides the ``castor-train`` and ``castor-eval`` commands.

   .. grid-item-card:: Reproducibility

      Training checkpoints record configuration, dataset identities, random
      number generator states, optimizer state, and scheduler state.

   .. grid-item-card:: API reference
      :link: api/castor_gw/index
      :link-type: doc

      Browse documentation generated from the packaged Python API.

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   api/castor_gw/index
