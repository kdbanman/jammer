# Motivation and starting context

This is the founding note for the project, captured close to verbatim from the
original write-up (2026-12-11). Only dictation slips were corrected. It records
intuitions and half-formed ideas on purpose: the point is to have our own
cohesive set of beliefs, ideas, and questions written down *before* getting
biased by prior art.

## The core belief

I have always believed that the human experience of music is baked in
predictive modeling, and that the recipe for truly expressive music
visualization would use predictive modeling. Most visualizers are simple real
time frequency domain things. They might be direct functions of music's
frequency domain representation, or they might be dynamical systems which are
perturbed by the frequency domain.

The human experience of music is to re-express that music. For example, in
dancing to a new song, the human internalizes the song as a dynamical system
approximating the actual music's (hidden) dynamical system, and they let their
body react to it. Or maybe a cleaner way of thinking about it is the mind/body
system of dance *is* the approximating dynamical system? As you can see, I
don't have this idea fully formed yet.

The intuition can be expressed as an analogy: much like different human
languages have a largely shared underlying representation space, so does
music. And neural translation models exploit that fact by using a shared
representation space to translate from one language to another. (Indeed, this
idea spans modalities. As far as I'm aware, models that can input or output
text, audio, or images are specifically designed and trained to have those
modalities share a representation space.) So my thought here is that a piece
of music, a dance to that music, or a dynamic visualization of that music are
all alternative expressions of the same underlying object in a representation
space.

## Time

Of course, music has a time component that language does not. Language is
sequential like music, but much less temporal than music. When you change the
pace or add temporal gaps and pauses, you're likely to fundamentally change or
even break a piece of music, but make only minor alterations to most language.
And only if it's spoken language.

I'm quite familiar with autoregressive neural language modeling, and how those
systems build up internal representations, but I'm much less familiar with how
that works with music. In particular, I'm really not sure how to bake in the
temporal sensitivity. Maybe it's part of tokenization, maybe it's part of
pre-token representation engineering. Maybe it's just part of the
architecture. I'm really not sure. So that's an area we can experiment. We can
draw upon prior art, because I know there's a lot of work in music modeling,
but I want to make sure we come up with our own cohesive set of beliefs,
ideas, and questions before getting too biased by prior art.

## Toward a concrete experiment

Before getting too wrapped up in planning, brainstorming, and ideation: I
don't want to let perfect be the enemy of good. I would like to drive towards
a concrete experiment: an ML model - I think a transformer - trained on open
licensed music to produce a dancing visualization.

### The first idea (recorded for lineage, not as the plan)

My first idea was a kind of autoencoder structure where an encoder model takes
a context window of frequency domain representations (or some other music
"token") and produces a representation that is exactly a set of motor torques
to an object in a physics simulation, and a decoder tries to predict the next
token/frequency domain representation of the music.

But I think this idea is too simple. Most importantly, I don't think it
actually captures the architecture of systems and models I described. And
secondly, I think in order for it to do something interesting and "dance-like"
there would need to be constraints and auxiliary rewards, like operating
within an environment containing gravity, an incentive to stay within a
certain average kinetic energy, and any other of a potentially infinite list
of MuJoCo-like environment config parameters that would be far too deep a
rabbit hole. Not to mention the fact that there would need to be a secondary
reinforcement learning loop to bake in those incentives.

So I want to pull way up from that idea. It's shared here only to show how I
got where I am.

### What I want instead

I would like something simpler that more honestly captures the ideas above.
I'm open to ideas here. Maybe an abstract visualization that happens in screen
space. I don't yet know what the relationship should be between the learned
representation and the pixels, but I'm pretty sure that the mapping from
representation to pixels should be learned somehow.

### The guiding vision

I have this vision of a piece of music that has a repeating chorus-like
structure that the model/visualization shows differently on the third
repetition because:

- **(A)** perhaps it sounds a little filtered/crunchy compared to the prior
  repetition, and, more crucially,
- **(B)** the representation "knows" (predicts, due to autoregressive
  training) that the third repetition is followed by a big breakdown.

(B) on an unseen song implies general music familiarity, so representation
training on a larger corpus. Perhaps a specific genre. This might be where it
makes sense to pull a pretrained model from prior art.
