"""Sentiment engine: Claude agents label news events, code scores them.

Agents never pick a score. Each returns fixed-schema labels (kind, direction,
materiality) and ``models/sentiment_score.py`` turns those into numbers, so a
change of weights never needs a new API call. Nothing here feeds the composite
score: ``sent_*`` fields are signals under measurement.
"""
