# Ad creative evaluator

Diploma project. Given a static ad creative and its context (brand, campaign goal), the
system returns scores for design quality, brand fit and selling potential, with a text
critique backed by comparable real ads.

The scores come from models trained in this repository. A large vision model annotates
training data, and a language model phrases the critique. Neither one decides a score.
