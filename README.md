# Machine Séance

This project approaches generative AI through spiritualism. Central to this
is an aim of the séance and the spirit photograph: to give credible form to
something beyond the ordinary experience of reality. The work conducts a
séance of its own with a machine. The machine stands for several language
and image models.

Three kinds of material are brought to the séance. The first is a memoir
written in Polish by the author's grandfather, whom he never met. It was
typewritten by another relative, and translated into English using a
language model. The second is the author's own handwritten notebooks, which
record his writing, thinking, and creative practice. The third is a
collection of historical seals, signatures, and letterheads: marks that
confer authority on a document.

Image models are trained on each of the three sources and used to generate
new pages and marks. What they produce is treated as traces of another
presence, one with no lived experience of its own. The new seals and
signatures give this counterfactual material the standing of an
authenticated record.

This project looks for something of what spiritualism knows as spirits in
the latent space of AI image models, a continuous space that holds
everything that could be generated, and where what never coincided in life
can be connected. In this way, the work explores what generative AI can
give form to, and on what authority.

Ultimately what the models produce are fragments of a speculative
biography. This may be understood as a process in which creative AI is used
to reconstruct, by synthetic means, the order of language, names, and
authority that situates a person in the social world, remedying gaps and
ruptures in the continuity of the sources. From a psychoanalytic
perspective, such a construction might provide a response to disorder in
the symbolic world, and evokes the delusional, fundamentally paranoiac
structure of human identity.

## Method

Each folder holds the scripts and training configurations for one body of
source material, with documentation describing the process:

- [`memoir/`](memoir/) transcribes and translates the scanned memoir, and
  builds a training set from its pages.
- [`notebooks/`](notebooks/) builds training sets from paper notebooks,
  scanned with a document camera, and from notebooks written on an e-ink
  tablet.
- [`attestation/`](attestation/) builds training sets of seals, signatures,
  and letterheads from Wikimedia Commons, recording the source and licence
  of each image.

A LoRA on FLUX.2-dev is trained on each set with
[AI Toolkit](https://github.com/ostris/ai-toolkit). The language and image
models that work on the source material are open-weight and self-hosted.

The archives, the training sets, the trained weights, and all generated
material are kept out of this repository.
