# [ingenieur-3-maia] TP2 (Language Models): corrected notebook

**From:** Luca Benedetto <luca.benedetto@telecom-sudparis.eu>

**Date:** Sat, 05 Dec 2026 00:17:05 +0100

**Message-ID:** <219d6bb2-25e4-434c-98cf-9efea879700f@telecom-sudparis.eu>

---

Hi everyone,

Today, two of you (thank you!) noticed a problem in the code for the TP2 
of the language models course.

*What's new:*
I have uploaded the fixed notebook to the course website. It is also 
attached to this email.

The new notebook has three changes (the same fix repeated in three 
sections).
Each one is marked in the code with the following comment:

     "# NOTE: new bit of code, to fix the issue in the previously 
released one."

Below each one, I left the old code commented out.

*What was wrong:*
In short, the issue was this line:

     logits = model(inputs)[:, -1, :]

This line takes the logits at the last token position, even when that 
positions is padding.
In that case, the model still "works" (it produces predictions) but it 
is asked to classify SPAM/non-SPAM with the mail "hidden" behind many 
[PAD] tokens. As a result, accuracy is quite poor.

The fix takes the logits at the last real (non-padding) token.

*What you should do:
*If you have submitted the TP or are close to finishing, don't worry. 
You are *not* expected to redo it with the updated code.
Grading will take this bug into account: we will assess your analysis of 
the behavior you observed, and low accuracy caused by the bug will not 
count against you.

If you are still at an early stage of the TP, please use the new 
notebook with the bug fixed.

Apologies for this, and feel free to reach out if you have any questions!

Best,
Luca Benedetto
