# Final presentation

- [PowerPoint slides](RMSNorm_CIFAR10_Final_Presentation.pptx): 14 editable slides with English speaker notes.
- [English speaker notes](speaker_notes.txt): the same notes in plain text for rehearsal and recording. Read the `SCRIPT` sections aloud; delivery cues and sources are not spoken.

The main presentation covers slides 1–12 and takes approximately 11–12 minutes at 135 words per minute. Slides 13–14 provide supporting measurements and references.

The narrative focuses on reconstructing the experiment, the results that reproduced, and the project's additional profiling findings. The central observation is that the accuracy ordering reproduced in the recorded runs, while the measured speed advantage depended on the normalization implementation.

Results use the training logs and profiling data committed at `dbf5213`. Accuracy uses one seed per variant. The built-in implementation comparison measures performance, not final classification accuracy.
