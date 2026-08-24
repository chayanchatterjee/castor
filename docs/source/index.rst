CASTOR documentation
====================

CASTOR is a transformer-based pipeline for gravitational-wave detection,
training, continuous-data inference, and sensitivity evaluation.

.. note::

   CASTOR is under active development. Interfaces may change before the first
   stable release.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Installation
      :link: installation
      :link-type: doc

      Choose a PyTorch build and install CASTOR and its optional scientific
      dependencies.

   .. grid-item-card:: Command-line tools
      :link: quickstart
      :link-type: doc

      Start with the ``castor-train`` and ``castor-eval`` workflows.

   .. grid-item-card:: Reproducibility
      :link: reproducibility
      :link-type: doc

      Training checkpoints record configuration, dataset identities, random
      number generator states, optimizer state, and scheduler state.

   .. grid-item-card:: API reference
      :link: api/castor_gw/index
      :link-type: doc

      Browse documentation generated from the packaged Python API.

.. toctree::
   :maxdepth: 2
   :caption: User guide
   :hidden:

   installation
   quickstart
   data
   training
   evaluation
   plotting
   cluster
   reproducibility

.. toctree::
   :maxdepth: 2
   :caption: Project
   :hidden:

   release

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   api/castor_gw/index
