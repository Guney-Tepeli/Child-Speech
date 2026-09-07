# Algorithms

What the reviewed methods are worth for this project's actual task: detecting
stuttering events in children's speech, with little labelled data, for a
thesis whose contribution is a proposed method rather than a survey.

The evidence is `Excel Tabloları/algoritmalar tablosu.xlsx`. The numbers below
come from that table; the judgements about fit are this project's.

## Two warnings before the ranking

**The rows are not comparable to each other.** The merged sheet mixes model
architectures (CNN, LSTM, GAT), feature extractors (MFCC, LPC), training
tricks (SMOTE, RFECV, QAT), interpretability tools (SHAP) and literature
review protocols (PRISMA, MARS, JBI, ICF). The last group are not algorithms
and should never appear in a model comparison.

**The accuracies are not comparable either.** GAT's 99% is binary dysarthria
classification on one dataset. Stuttering event detection is a different
problem: heavily imbalanced, labelled at points in time, and scored on
event-level F1 and per-class recall. A clip-level accuracy figure says almost
nothing about it. Any table in the thesis that lists these numbers side by
side has to say what task each one was measured on, or it misleads.

## Tier 1 — the core stack

**Self-supervised acoustic encoders (wav2vec 2.0, XLS-R, WavLM).** The lowest
headline number in the table, 76.9%, and the only one that means anything
here: it was reached with about 30 minutes of labelled child speech, and it
showed the least variance across folds. Every 90%+ figure in the table assumes
data this project does not have. WavLM is already cached locally and already
running in `interpreting.py`. One change is needed: it currently mean-pools
across time, which has to become frame-level output.

**BiLSTM or a small transformer head over the encoder.** RNN/LSTM reports
90-97% on fluency tasks and BiLSTM 94.1%, and the reason is structural rather
than lucky: they keep the sequence. Stuttering is defined temporally — a
repetition is the same unit recurring, a block is a silence where speech was
expected. Mean-pooling is defensible for child versus adult, which is a
property of a whole clip. It is indefensible for a disfluency, which is an
event at a point in time.

**MFCC with classical ML (SVM, LDA, XGBoost) as the baseline.** 85-95% on
binary tasks, and LDA with SMOTE reached 93% on landmark features. These are
not competitors, they are the floor. A thesis that proposes a method has to
show it beats a competent simple model on the same split; without that the
proposal is unfalsifiable. They also train in minutes and are easy to debug.

**Class weighting, and SMOTE only if that fails.** Disfluent frames are a
small minority, so the imbalance is structural rather than accidental. The
table credits SMOTE with improving minority-class performance, but applying it
to frame-level acoustic features synthesises physically implausible examples;
class weights or focal loss are safer first moves. `interpreting.py` already
uses `class_weight="balanced"`.

## Tier 2 — high value for this project, second phase

**Transfer and multi-task learning, adult to child.** The direct answer to
data scarcity: SEP-28k is largely adult, child stuttering data is scarce.
Pre-train on adult disfluency, fine-tune on child. The table's caveat holds —
adult patterns do not map cleanly onto children, whose speech is both more
variable and anatomically different.

**Vocal tract length normalisation.** This project has already measured that
difference: formant dispersion sits at 1149 Hz for the corpus children against
805-882 Hz for the adult segments. VTLN is the standard way to close that gap,
and `acoustic_age.py` already computes the formants it needs.

**SHAP, or attention weights as an explanation.** For a clinical target,
interpretability is not optional. A therapist wants to see where the block is,
not a probability. This is also the only genuine advantage the GAT row claims:
its attention mechanism shows which features drove the decision.

**Acoustic landmarks (SpeechMark) and syllabic cluster analysis.** The most
overlooked rows in the table and among the best fits, because they need no
transcript and no ASR. The study behind them separated typically developing
from disordered speech across 1952 samples from 60 children. Transcripts are
exactly what stuttering breaks — a repetition is not in the expected sequence
— and syllable count and duration are direct fluency measures. Cheap,
interpretable, and worth standing next to the Tier 1 baseline.

## Tier 3 — usable with care

**CNN on mel spectrograms.** Around 90% in controlled settings, but 77-79%
once asked to separate four defect classes, stuttering at 78.95%. It captures
local patterns and not long-range temporal structure, while repetition
intervals run to hundreds of milliseconds. Use it as a feature extractor in
front of a sequence head, not on its own.

**Speech enhancement (MFFR-Net, SRU).** STOI up 17.3%, PESQ up 0.69, and the
caveat in the table matters more than the gains: these models are trained on
clean or synthetically noisy speech and barely validated on pathological
speech.

This collides with the preprocessing chain. A block *is* a silence, and
aggressive gating treats silence as non-speech and removes it. The chain
already silences a large share of some clips — 72% of the samples in the worst
one. Enhancement tuned for intelligibility can erase the very evidence the
detector needs. For the stuttering path the VAD stage should be disabled or
made silence-preserving, which reverses the direction of ToDo.md item 4.

**GAT with LPC features and hybrid optimisation.** The 99% is one dysarthria
dataset on a binary task, and the paper's own limitation is that
generalisation depends on that dataset, language and dialect. The Siberian
Tiger–Sand Cat optimiser is marginal in the literature. The LPC half is the
interesting half: lightweight, noise-resistant, and already implemented here.
Try the features now, leave the architecture for later.

**GMM, negative binomial regression, CatBoost, Extra Trees, RFECV, QAT.** All
legitimate, none directional. RFECV and QAT belong to a tuning phase, GMM and
negative binomial regression to statistical analysis, CatBoost to the
classical ML family already covered above.

## Tier 4 — do not use for this task

**ASR of any kind, including Whisper and LENA.** Word error rates of 9.3-53.3%
on children's speech, and around 23% for children with moderate autism. The
sharpest line in the whole table is that Whisper can miss clinically salient
phenomena such as pauses and repetitions entirely — which is precisely what
stuttering is. Any architecture routed through a transcript inherits that
error. Keep ASR for producing a session transcript as a separate deliverable,
not inside the detection path.

**Goodness of Pronunciation and forced alignment.** Both need accurate
phoneme alignment and a clean transcript. Stuttering breaks alignment by
construction. These are articulation tools, not fluency tools.

**TTS, TTI and LLM chatbots.** Therapy-application features rather than
detection methods. The table's own note on LLMs is a high risk of
hallucination producing therapeutically wrong guidance for vulnerable users.

**PRISMA, MARS, JBI, ICF.** Review protocols, an app rating scale and a
conceptual framework. They belong in the thesis's methodology chapter as
review method, never in a model comparison.

## What this implies for the thesis

The contribution is a proposed method, so the shape is fixed: baselines first,
proposal second, and the proposal has to beat the baselines on an identical
speaker-disjoint split with the same metric.

- **Baselines.** MFCC with classical ML, and a published deep model on the
  same data. Two floors, one simple and one respectable.
- **The proposal.** The gap this review actually exposes is that the
  interpretable line of work (landmarks, syllabic clusters, LPC) and the
  label-efficient line (self-supervised encoders) have not been combined. A
  hybrid that feeds both into a sequence model, and can point at which
  evidence fired, is a defensible contribution rather than another
  wav2vec-plus-BiLSTM.
- **Metrics.** Event-level F1 and per-class recall, not clip accuracy.
- **Statistics.** Multiple seeds or `LeaveOneGroupOut`, reported as mean and
  spread. A single run is not a result.
- **Ablation.** The preprocessing measurements already collected are one
  ablation axis for free; the VAD question above is another.
