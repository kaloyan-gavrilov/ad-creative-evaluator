# Ad creative evaluator

Diploma project. Given a static ad creative and its context (brand, campaign goal), the
system returns scores for design quality, brand fit and selling potential, with a text
critique backed by comparable real ads.

The scores come from models trained in this repository. A large vision model annotates
training data, and a language model phrases the critique. Neither one decides a score.

## Status

Done: corpus import with quality checks, brand-level split, campaign grouping v1.
Next: corruption generator, image embeddings, teacher annotation.

## Documents

- [Reproduce the data](docs/reproduce.md)
- [Data sources, rights and personal data](docs/data-sources.md)
- [Teacher labels](docs/teacher-labels.md)
- [AI use log](docs/ai-use-log.md)
