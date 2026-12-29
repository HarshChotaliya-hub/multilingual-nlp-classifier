# Model card

## Intended use

This educational model classifies short English or Hindi statements for relevance to data science and machine learning. A positive label includes affirmative study or interest as well as work experience. It does not verify claims or assess a person's ability. Do not use it to make hiring decisions.

## Training and evaluation

The dataset contains 128 authored scenarios with an English and Hindi version of each. The train, validation and test partitions contain 76, 26 and 26 scenarios respectively. Translations stay in the same partition. The selected word and character TF-IDF pipeline uses logistic regression. See the saved metrics and split manifest for details.

The held-out macro F1 is 0.846, compared with 0.333 for the majority baseline. Each language has 26 test texts. These texts are paired, and the small sample does not support strong conclusions about language parity.

## Limitations

The examples are synthetic, short and often follow similar sentence patterns. The Hindi examples frequently contain English technical terms. No independent annotator reviewed them. The model can miss negation and confuse administrative work with technical work. It has not been evaluated on full resumes, Romanized Hindi, other languages or real applications. Scores are uncalibrated.

## Before any real use

Collect consented, representative text with clear annotation rules. Review disagreements and evaluate on independent sources and time periods. Examine errors across languages and text styles. Establish privacy controls, human review and a monitoring plan before deploying a service.
